"""Run a planned cover-and-sample sequence. Motion stays inside the controller."""

from __future__ import annotations

import math
import threading
import time
import uuid

from app.config import ARM_JOINTS, Config
from app.cover import (
    JAW_TOOLS,
    apply_mouth_offset,
    apply_move_scale,
    cover_pose_at_distance,
    cover_still_low,
    descent_block,
    descent_gate,
    jaw_refusal,
    target_point_mm,
    target_reach_problem,
    tilt_reference,
    vertical_cover_pose,
)
from app.enose import ENose
from app.geometry import aim_from_bbox, classify_table_point, grip_for_bbox
from app.motion import MotionController
from app.planner import Planner, _words_fit
from app.vision import Vision


class MissionError(Exception):
    def __init__(self, message: str, status_code: int = 400):
        super().__init__(message)
        self.message = message
        self.status_code = status_code


class Mission:
    def __init__(self, cfg: Config, motion: MotionController, vision: Vision, enose: ENose, planner: Planner, store=None):
        self.cfg = cfg
        self.motion = motion
        self.vision = vision
        self.enose = enose
        self.planner = planner
        self.store = store
        self._lock = threading.RLock()
        self.picked = False
        self._descent_reason = ""
        self._bound_map: dict = {}
        self._cancel = threading.Event()
        self._clarify = threading.Event()
        self._clarify_value: dict | None = None
        self._thread: threading.Thread | None = None
        self._request = ""
        self._answers: list[dict] = []
        self._pinned = None
        self._contents: dict[str, str] = {}
        self._contents_for = ""
        self._container_ids: set[str] = set()
        self.settings_epoch = 0
        self.status = "idle"
        self.phase = "idle"
        self.plan: dict | None = None
        self.clarification: dict | None = None
        self.timeline: list[dict] = []
        self.record = {"request": "", "selected": None, "completed": []}
        self.last_stop: dict | None = None
        self.hold_remaining_s: int | None = None
        self.hold_total_s: float | None = None
        self.hold_label = ""
        self.error = ""
        self.outcome = ""
        self._seq = 0
        self.on_change = lambda: None

    def export(self) -> dict:
        with self._lock:
            return {
                "status": self.status,
                "phase": self.phase,
                "plan": self.plan,
                "clarification": self.clarification,
                "timeline": list(self.timeline),
                "record": {
                    "request": self.record["request"],
                    "selected": self.record["selected"],
                    "completed": list(self.record["completed"]),
                },
                "last_stop": self.last_stop,
                "hold_remaining_s": self.hold_remaining_s,
                "hold_total_s": self.hold_total_s,
                "hold_label": self.hold_label,
                "error": self.error,
                "outcome": self.outcome,
                "running": self._thread is not None and self._thread.is_alive(),
            }

    def command(self, text: str) -> dict:
        if self._running():
            raise MissionError("A mission is running. Stop it before planning another.", 409)
        if text.strip().lower() in {"stop", "e-stop", "estop", "abort", "halt"}:
            return {"kind": "stop", "stop": self.stop()}
        self._request = text.strip()
        self._answers = []
        self._pinned = None
        self._contents = {}
        self._contents_for = ""
        self._container_ids = set()
        self.vision.capture("plan")
        self._log("planning", "observation", _describe(self.vision.observations))
        return {"kind": "plan", "plan": self._build_plan()}

    def select_object(self, object_id: str) -> dict:
        if self._running():
            raise MissionError("A mission is running. Stop it before choosing another object.", 409)
        item = next((obs for obs in self.vision.observations if obs.id == object_id and not obs.held), None)
        if item is None:
            raise MissionError("That detection is not in the current look. Look again, then choose it.")
        self._request = item.name
        self._answers = []
        self._pinned = item
        self._contents = {}
        self._contents_for = ""
        self._container_ids = set()
        self._log("planning", "observation", _describe(self.vision.observations))
        result = self.planner.plan_for_object(item, self.enose.mode)
        return {"kind": "plan", "plan": self._apply(result)}

    def clarify(self, text: str | None = None, object_id: str | None = None) -> dict:
        answer = {"text": text or "", "object_id": object_id}
        if self._running() and self.status == "awaiting_clarification":
            self._clarify_value = answer
            self._clarify.set()
            return {"kind": "plan", "plan": self.export()}
        if self.status != "awaiting_clarification":
            raise MissionError("The planner is not waiting for an answer.")
        if self._contents_for:
            self._contents[self._contents_for] = (text or "").strip()
            self._contents_for = ""
        self._answers.append(answer)
        if self._pinned is not None:
            result = self.planner.plan_for_object(self._pinned, self.enose.mode)
            return {"kind": "plan", "plan": self._apply(result)}
        return {"kind": "plan", "plan": self._build_plan()}

    def _recover_motion(self) -> dict:
        """Read the arm after a stop or a board reset so the next run can move."""
        robot = self.motion.export()
        if robot["execution_mode"] != "armed":
            if not robot["joints_known"]:
                raise MissionError("Commanded joint angles are unknown. Sync status or reset the dry-run pose.")
            return robot
        if not robot["serial_connected"]:
            raise MissionError(
                "Armed motion needs a synchronized serial status. Connect and query status, or switch to dry-run."
            )
        if robot["synced"] and not robot["needs_status_sync"] and robot["joints_known"]:
            return robot
        result = None
        for _ in range(2):
            result = self.motion.sync_status()
            robot = self.motion.export()
            if result.ok and robot["synced"] and robot["joints_known"]:
                return robot
        detail = result.detail if result is not None else "Status did not synchronize."
        raise MissionError(
            "Armed motion needs a synchronized serial status. Connect and query status, or switch to dry-run. " + detail
        )

    def run(self) -> dict:
        if self._running():
            raise MissionError("A mission is already running.", 409)
        if self.clarification is not None or self.status == "awaiting_clarification":
            raise MissionError("Answer the question before running.")
        if not self.plan or self.plan.get("status") != "ready":
            raise MissionError("Plan a command before running.")
        if self.plan.get("epoch") != self.settings_epoch:
            raise MissionError("Device settings changed. Plan again before running.")
        self._cancel.clear()
        self.motion.release_cancel()
        robot = self._recover_motion()
        self.motion.release_cancel()
        self.motion.set_mission_active(True)
        with self._lock:
            self.status = "running"
            self.phase = "scanning"
            self.outcome = ""
            self.error = ""
        self._touch()
        plan = self.plan
        self._thread = threading.Thread(target=self._execute, args=(plan,), name="mission", daemon=True)
        self._thread.start()
        return {"started": True, "mission_id": plan["id"]}

    def stop(self) -> dict:
        """Software stop. UART stop is sent by the motion controller, not the planner."""
        self._cancel.set()
        self._clarify.set()
        result = self.motion.stop()
        thread = self._thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=2.0)
        payload = {
            "software_stop": result.software_stop,
            "uart_sent": result.uart_sent,
            "acknowledged": result.acknowledged,
            "detail": result.detail,
        }
        with self._lock:
            self.last_stop = payload
            self.clarification = None
            self.hold_remaining_s = None
            self.hold_label = ""
            self.status = "stopped"
            self.phase = "stopped"
            self.outcome = "stopped"
            self._seq += 1
            self.timeline.append(
                {
                    "id": self._seq,
                    "ts": time.time(),
                    "phase": "stopped",
                    "level": "error",
                    "message": result.detail,
                }
            )
        self._touch()
        return payload

    def note_settings_changed(self) -> None:
        self.settings_epoch += 1
        self._touch()

    def _build_plan(self) -> dict:
        result = self.planner.plan(
            self._request,
            self.vision.observations,
            self.enose.mode,
            self._answers,
        )
        return self._apply(result)

    def _apply(self, result) -> dict:
        with self._lock:
            self.record["request"] = self._request
            self.record["completed"] = []
            self.error = ""
            if result.status == "clarification":
                self.status = "awaiting_clarification"
                self.phase = "idle"
                self.plan = None
                self.outcome = ""
                self.clarification = {"question": result.question, "options": result.options}
                self.record["selected"] = None
                self.vision.set_selected(None)
            elif result.status == "unavailable":
                self.status = "idle"
                self.phase = "idle"
                self.plan = None
                self.clarification = None
                self.outcome = "unavailable"
                self.error = result.summary
                self.vision.set_selected(None)
            else:
                selected = next((item for item in result.targets if item.get("object_id")), None)
                if selected and self._ask_contents(selected):
                    self.status = "awaiting_clarification"
                    self.phase = "idle"
                    self.plan = None
                    self.outcome = ""
                    self.clarification = {
                        "question": f"What is inside the {selected['name']}?",
                        "options": [],
                        "expects_text": True,
                    }
                    self.record["selected"] = {"id": selected["object_id"], "name": selected["name"]}
                    self.vision.set_selected(selected.get("object_id"))
                else:
                    self.clarification = None
                    self.outcome = ""
                    self.plan = {
                        "id": uuid.uuid4().hex[:8],
                        "status": "ready",
                        "epoch": self.settings_epoch,
                        "planner": result.planner,
                        "planner_note": result.planner_note,
                        "intent": result.intent,
                        "summary": result.summary,
                        "final_state": result.final_state,
                        "enose_note": result.enose_note,
                        "steps": result.steps,
                        "targets": result.targets,
                    }
                    self.status = "ready"
                    self.phase = "idle"
                    self.record["selected"] = (
                        None
                        if selected is None
                        else {"id": selected["object_id"], "name": selected["name"]}
                    )
                    self.vision.set_selected(None if selected is None else selected.get("object_id"))
            self._seq += 1
            message = self.error or (self.clarification or {}).get("question") or (self.plan or {}).get("summary") or ""
            if message:
                self.timeline.append(
                    {
                        "id": self._seq,
                        "ts": time.time(),
                        "phase": "planning",
                        "level": "clarify" if self.clarification else "error" if self.error else "info",
                        "message": message,
                    }
                )
            snapshot = self.export()
        self._touch()
        return snapshot

    def _execute(self, plan: dict) -> None:
        skipped: set[int] = set()
        self.picked = False
        self._bound_map = {}
        try:
            for step in plan["steps"]:
                if self._cancel.is_set():
                    break
                index = step.get("object_index")
                if index in skipped and step["tool"] not in {"park", "scan", "report_scene"}:
                    continue
                outcome = self._step(step, plan)
                if outcome == "stop" or self._cancel.is_set():
                    break
                if outcome == "skip" and index is not None:
                    skipped.add(index)
                    continue
                if outcome == "abort":
                    with self._lock:
                        self.status = "blocked"
                        self.phase = "blocked"
                        self.outcome = "blocked"
                    break
                if outcome == "fail":
                    self._park_if_safe()
                    with self._lock:
                        self.status = "blocked"
                        self.phase = "blocked"
                        self.outcome = "blocked"
                    break
                with self._lock:
                    self.record["completed"].append(step["tool"])
            else:
                with self._lock:
                    if self.status == "running":
                        if skipped and not self.picked:
                            self.status = "blocked"
                            self.phase = "blocked"
                            self.outcome = "skipped"
                        else:
                            self.status = "complete"
                            self.phase = "complete"
                            self.outcome = "complete"
                        self._seq += 1
                        if self.outcome == "complete":
                            closing = plan.get("final_state") or "Mission finished."
                            level = "info"
                        else:
                            closing = "The cover was not lowered. The object stays where it was."
                            level = "error"
                        self.timeline.append(
                            {
                                "id": self._seq,
                                "ts": time.time(),
                                "phase": self.phase,
                                "level": level,
                                "message": closing,
                            }
                        )
        finally:
            self.motion.release_cancel()
            self.motion.set_mission_active(False)
            self._touch()

    def _step(self, step: dict, plan: dict) -> str:
        tool = step["tool"]
        if tool in JAW_TOOLS or step.get("purpose") == "confirm_pickup":
            self._phase("blocked")
            self._log("blocked", "error", jaw_refusal(tool if tool in JAW_TOOLS else "confirm a pickup"))
            return "abort"
        self._phase_for(tool)
        self._log(self.phase, "action", step["detail"])
        if tool == "scan":
            return self._scan(plan)
        if tool == "inspect":
            if step.get("purpose") == "confirm_pickup":
                return self._confirm_pickup(step)
            if plan.get("planner") == "selected":
                self._log("scanning", "observation", _describe(self.vision.observations))
                return "ok"
            self._sync_arm()
            items = self.vision.capture("inspect")
            self._log("scanning", "observation", _describe(items))
            return "ok"
        if tool == "report_scene":
            items = self.vision.observations
            self._log("scanning", "observation", _describe(items))
            return "ok"
        if tool == "locate":
            return self._locate(step)
        if tool == "approach":
            return self._approach(step)
        if tool == "align":
            return self._align(step)
        if tool == "lower":
            return self._lower(step)
        if tool == "baseline_odor":
            return self._baseline(step)
        if tool == "sample_odor":
            return self._sample(step)
        if tool == "raise":
            return self._raise(step)
        if tool == "cleanup_odor":
            return self._cleanup(step)
        if tool == "tilt":
            return self._tilt(step)
        if tool == "park":
            return self._park()
        self._log(self.phase, "error", f"{tool} is not available on this arm.")
        return "abort"

    def _scan(self, plan: dict) -> str:
        if plan.get("planner") == "selected":
            name = ((plan.get("targets") or [{}])[0].get("name")) or "object you selected"
            self._log("scanning", "info", f"Keeping the {name} you selected. The arm follows it while it moves.")
            self._log("scanning", "observation", _describe(self.vision.observations))
            return "ok"
        poses = self._viewpoints(plan)
        # On a real camera, identify once from the last viewpoint. The wrist still
        # visits each selected pose, and that last look stays fresh for locate.
        look_at = max(0, len(poses) - 1)
        for index, pose in enumerate(poses):
            outcome = self._move(pose.angles(), self._servo("park"), slow=False)
            if outcome != "ok":
                return outcome
            self._sync_arm()
            if self.vision.mode != "hardware" or index == look_at:
                self.vision.capture("scan")
        self._log("scanning", "observation", _describe(self.vision.observations))
        return "ok"

    def _viewpoints(self, plan: dict):
        """Face the known target. A full sweep starts in the middle, not on the left."""
        poses = list(self.cfg.scan)
        if not poses:
            return poses
        wanted: list[float] = []
        for target in plan.get("targets") or []:
            zone = self.cfg.zones.get(target.get("zone") or "")
            if zone is not None:
                wanted.append(zone.approach.base)
        if not wanted:
            middle = len(poses) // 2
            return [poses[middle]] + [pose for index, pose in enumerate(poses) if index != middle]
        chosen = []
        used: set[int] = set()
        for base in wanted:
            nearest = min(range(len(poses)), key=lambda index: (abs(poses[index].base - base), index))
            if nearest in used:
                continue
            used.add(nearest)
            chosen.append(poses[nearest])
        return chosen

    def _locate(self, step: dict) -> str:
        self._sync_arm()
        if self.vision.export()["stale"]:
            self.vision.capture("locate")
        bound = self._resolve_live(step)
        if bound is None:
            self._log(
                "target_found",
                "error",
                f"I don't see {step.get('description') or 'that object'} after scanning. I did not lower the cover.",
            )
            return "skip"
        self._remember(bound)
        zone = None
        if bound["localizable"]:
            zone, _reason = classify_table_point(
                bound["table_x"],
                bound["table_y"],
                self.cfg,
                zone_id=bound.get("zone"),
            )
        if zone is None:
            bound["zone"] = None
            bound["aim"] = aim_from_bbox(bound.get("bbox") or [280, 200, 80, 80], self.cfg)
            point = target_point_mm(bound, self.cfg)
            if point is not None:
                bound["table_x"] = round(point[0])
                bound["table_y"] = round(point[1])
            self._bounds()[step["object_index"]] = bound
            refused = self._refuse_if_too_far(bound, step)
            if refused:
                return refused
            distance = math.hypot(point[0], point[1]) if point is not None else None
            where = f", about {distance:.0f} mm from the base" if distance is not None else ""
            self._phase("target_found")
            self._log(
                "target_found",
                "observation",
                f"Target found: {bound['name']}{where}. "
                "Higher in the picture is farther from the arm, and lower is nearer.",
            )
            return "ok"
        bound["zone"] = zone.id
        bound["aim"] = None
        self._bounds()[step["object_index"]] = bound
        refused = self._refuse_if_too_far(bound, step)
        if refused:
            return refused
        self._phase("target_found")
        self._log("target_found", "observation", f"Target found: {bound['name']} in {zone.id}.")
        return "ok"

    def _approach(self, step: dict) -> str:
        # Locate is folded in: bind the live target, then move to it.
        if self._require_bound(step) is None:
            outcome = self._locate(step)
            if outcome != "ok":
                return outcome
        bound = self._require_bound(step)
        if bound is None:
            return "skip"
        self._phase("approaching")
        self._refresh_aim(bound)
        refused = self._refuse_if_too_far(bound, step)
        if refused:
            return refused
        if bound.get("aim"):
            self._log("approaching", "info", f"Reaching out over the {bound['name']} with the cup still clear.")
        return self._move(
            self._arm_pose(bound, "approach"),
            self._servo("park"),
            slow=False,
            follow=self._cover_follow(bound, "approach"),
        )

    def _align(self, step: dict) -> str:
        bound = self._require_bound(step)
        if bound is None:
            return "skip"
        self._phase("aligning")
        self._refresh_aim(bound)
        self._log(
            "aligning",
            "info",
            f"Turning the cup so the opening faces straight down over the {bound['name']}. The arm stays put.",
        )
        return self._move(
            self._arm_pose(bound, "align"),
            self._servo("sample"),
            slow=False,
            follow=self._cover_follow(bound, "align"),
        )

    def _lower(self, step: dict) -> str:
        bound = self._require_bound(step)
        if bound is None:
            return "skip"
        self._phase("lowering")
        block, note = descent_gate(self.cfg.tool, self.motion.mode == "armed")
        if note:
            self._log("lowering", "info", note)
        if block:
            self._log("lowering", "error", block)
            return "abort"
        self._refresh_aim(bound)
        refused = self._refuse_if_too_far(bound, step)
        if refused:
            return refused
        pose, endpoint = self._covering_pose(bound)
        start = list(bound.get("bbox") or [])
        live = self._live_object(bound["object_id"])
        started_uncertain = bool(live is not None and live.uncertain)
        self._log(
            "lowering",
            "action",
            f"Dropping the cup straight down over the {bound['name']} until the rim reaches the {endpoint}. "
            f"The opening stays facing down. Its place stays ({bound.get('table_x')}, {bound.get('table_y')}). "
            "The rim is not pushed into the surface, and servo stall is not used as contact.",
        )
        outcome = self._move(
            pose,
            self._servo("sample"),
            slow=True,
            follow=self._watch_descent(bound, pose, start, started_uncertain),
        )
        if self._descent_reason:
            self._descent_reason = ""
            self._cancel.clear()
            self.motion.release_cancel()
            return "abort"
        return outcome

    def _raise(self, step: dict) -> str:
        bound = self._require_bound(step)
        if bound is None:
            return "skip"
        self._phase("retracting")
        self._log("retracting", "action", f"Raising the cup straight up until it is clear of the {bound['name']}.")
        return self._move(
            self._arm_pose(bound, "raise"),
            self._servo("sample"),
            slow=True,
            follow=self._cover_follow(bound, "raise"),
        )

    def _tilt(self, step: dict) -> str:
        bound = self._require_bound(step)
        if bound is None:
            return "skip"
        self._phase("retracting")
        current = self.motion.export()["angles"]
        if cover_still_low(current, self._arm_pose(bound, "lower"), self._arm_pose(bound, "raise")):
            self._log(
                "retracting",
                "error",
                "The cover is still near the sampling height. It will not tilt until it has been raised clear of the object.",
            )
            return "abort"
        self._log("retracting", "info", tilt_reference(self.cfg.tool))
        if any(current.get(name) is None for name in ARM_JOINTS):
            self._log("retracting", "error", "Joint angles are unknown, so the cover will not tilt.")
            return "abort"
        arm = {name: float(current[name]) for name in ARM_JOINTS}
        return self._move(arm, self._servo("park"), slow=True)

    def _watch_descent(self, bound: dict, pose: dict, start_bbox: list, started_uncertain: bool):
        tolerance = float(self.cfg.tool.descent_tolerance_px)

        def current() -> dict:
            live = self._live_object(bound["object_id"])
            uncertain = bool(live is not None and getattr(live, "uncertain", False) and not started_uncertain)
            live_box = None if live is None else getattr(live, "bbox", None)
            reason = descent_block(start_bbox, live_box, tolerance, uncertain)
            if reason and not self._descent_reason:
                self._descent_reason = reason
                self._log("lowering", "error", reason)
                self._cancel.set()
            return pose

        return current

    def _servo(self, kind: str) -> float:
        if kind == "sample":
            return float(self.cfg.tool.sample_servo_deg)
        return float(self.cfg.tool.park_servo_deg)

    def _grasp(self, step: dict) -> str:
        bound = self._require_bound(step)
        if bound is None:
            return "skip"
        self._phase("grasping")
        self._refresh_aim(bound)
        outcome = self._move(
            self._arm_pose(bound, "grasp"),
            self.cfg.gripper_open,
            slow=False,
            follow=self._aim_follow(bound, "grasp"),
        )
        if outcome != "ok":
            return outcome
        zone = self.cfg.zones.get(bound.get("zone") or "")
        return self._close_on(bound, zone)

    def _close_on(self, bound: dict, zone) -> str:
        if self.vision.export()["stale"]:
            self._log("grasping", "info", "The last observation is stale. Taking a new frame before closing the gripper.")
            self._sync_arm()
            self.vision.capture("pre-grasp")
        live = self._live_object(bound["object_id"])
        if zone is not None and live and live.zone and live.zone != zone.id and live.localizable:
            new_zone, reason = classify_table_point(live.table_x, live.table_y, self.cfg, zone_id=live.zone)
            if new_zone is None:
                self._log("grasping", "error", reason + " I stopped before closing.")
                return "fail"
            self._log("grasping", "observation", f"The {bound['name']} is now in {new_zone.id}. Replanning the grasp.")
            bound["zone"] = new_zone.id
            outcome = self._move(new_zone.grasp.angles(), self.cfg.gripper_open, slow=False)
            if outcome != "ok":
                return outcome
            zone = new_zone
        elif live is None and zone is not None:
            self._log("grasping", "error", f"I can no longer see the {bound['name']}. I did not close the gripper.")
            return "fail"
        angle = int(round(bound["close_angle"]))
        self._log(
            "grasping",
            "action",
            f"Closing the gripper to {angle}° for the {bound['name']}. "
            "This is a commanded angle; the firmware does not report grip force.",
        )
        current = self.motion.export()["angles"]
        arm = {name: current[name] for name in ARM_JOINTS}
        outcome = self._move(arm, angle, slow=False)
        if outcome != "ok":
            return outcome
        closed = self.motion.export()["angles"]
        if all(closed.get(name) is not None for name in ARM_JOINTS):
            bound["picked_pose"] = {name: float(closed[name]) for name in ARM_JOINTS}
        grasped = self.vision.attempt_grasp(bound["object_id"])
        if not grasped:
            self._log("grasping", "observation", f"The close command finished, but the {bound['name']} may still be on the table.")
        return "ok"

    def _lift_bound(self, step: dict) -> str:
        bound = self._require_bound(step)
        if bound is None:
            return "skip"
        return self._lift(bound)

    def _lift(self, bound: dict) -> str:
        current = self.motion.export()["angles"]
        if any(current[name] is None for name in ARM_JOINTS):
            self._log("grasping", "error", "Joint angles became unknown. I will not keep lifting.")
            return "abort"
        target = self._arm_pose(bound, "lift")
        start = {name: float(current[name]) for name in ARM_JOINTS}
        segments = max(1, self.cfg.lift_segments)
        for index in range(1, segments + 1):
            blend = index / segments
            arm = {
                name: start[name] + (target[name] - start[name]) * blend
                for name in ARM_JOINTS
            }
            outcome = self._move(arm, bound["close_angle"], slow=True)
            if outcome != "ok":
                return outcome
        return "ok"

    def _confirm_pickup(self, step: dict) -> str:
        bound = self._require_bound(step)
        if bound is None:
            return "skip"
        for attempt in (1, 2):
            self._sync_arm()
            self.vision.capture("confirm")
            seen = self._live_object(bound["object_id"])
            track = self.vision.tracks.get(bound["object_id"])
            if track and track.held and seen and seen.held:
                self._log("grasping", "observation", f"The {bound['name']} moved with the gripper.")
                self.picked = True
                return "ok"
            if track and track.held and seen is None:
                self._log(
                    "grasping",
                    "observation",
                    f"The {bound['name']} is not in the fresh frame. The pickup is uncertain because the view is obstructed.",
                )
                self.picked = True
                return "ok"
            if bound.get("aim"):
                self._log(
                    "grasping",
                    "observation",
                    f"The close on the {bound['name']} was commanded. The camera cannot prove it is in the gripper.",
                )
                self.picked = True
                return "ok"
            if attempt == 1:
                self._log(
                    "grasping",
                    "error",
                    f"The {bound['name']} is still on the table. The pickup did not happen. Trying once more.",
                )
                zone = self.cfg.zones.get(track.zone if track else bound["zone"])
                if zone is None:
                    return "fail"
                if self._move(zone.approach.angles(), self.cfg.gripper_open, slow=False) != "ok":
                    return "abort"
                if self._move(zone.grasp.angles(), self.cfg.gripper_open, slow=False) != "ok":
                    return "abort"
                if self._close_on(bound, zone) != "ok":
                    return "abort"
                if self._lift(bound) != "ok":
                    return "abort"
                continue
            self._log("grasping", "error", f"The {bound['name']} is still on the table after a second look. Stopping this pickup.")
            return "fail"
        return "fail"

    def _baseline(self, step: dict) -> str:
        bound = self._require_bound(step)
        if bound is None:
            return "skip"
        self._phase("baselining")
        seconds = float(self.cfg.baseline_s)
        self._log(
            "baselining",
            "action",
            f"Reading the clean-air baseline for {seconds:g} s before covering the {bound['name']}. The arm stays still.",
        )
        return self._odor_stage("baseline", seconds, bound, save=False)

    def _sample(self, step: dict) -> str:
        bound = self._require_bound(step)
        if bound is None:
            return "skip"
        self._phase("sampling")
        placed = self._sampling_position_problem(bound)
        if placed:
            self._log("sampling", "error", placed)
            return "abort"
        seconds = float(self.cfg.sample_hold_s)
        simulated = self.enose.mode == "mock" or (self.motion.mode != "armed" and not (self.enose.mode == "hardware" and self.enose.uses_tcp()))
        self._log(
            "sampling",
            "action",
            f"{'Simulated sampling' if simulated else 'Sampling'} for {seconds:g} s over the {bound['name']}. "
            "The timer starts now that the cover is at the covering pose. "
            "The arm and cover tilt stay still. "
            + (
                "This is not a real odor measurement. The object stays on the surface."
                if simulated
                else "The object stays on the surface."
            ),
        )
        return self._odor_stage("sample", seconds, bound, save=True)

    def _cleanup(self, step: dict) -> str:
        bound = self._require_bound(step)
        if bound is None:
            return "skip"
        self._phase("cleaning")
        seconds = float(self.cfg.cleanup_s)
        self._log(
            "cleaning",
            "action",
            f"Cleaning the e-nose for {seconds:g} s now that the cup is clear of the {bound['name']}. The arm stays still.",
        )
        return self._odor_stage("cleanup", seconds, bound, save=False)

    def _odor_stage(self, stage: str, seconds: float, bound: dict, save: bool) -> str:
        """Baseline, sample, or cleanup. None of these command a joint."""
        live_tcp = self.enose.mode == "hardware" and self.enose.uses_tcp()
        triggered = None
        if live_tcp:
            triggered = self.enose.begin_stage(stage, seconds, bound["name"], self._cancel)
            if triggered.get("ok"):
                self._log(self.phase, "action", triggered["detail"])
        if not self._dwell(seconds, stage):
            if live_tcp:
                self.enose.cancel_trigger()
            self._log(self.phase, "error", "Stop cancelled the smell step. The arm stays where it is.")
            return "stop"
        if live_tcp:
            if triggered and not triggered.get("ok"):
                self._log(self.phase, "error", triggered.get("detail") or "The e-nose did not start.")
                return "ok"
            if self._cancel.is_set():
                self.enose.cancel_trigger()
                return "stop"
            reading = self.enose.finish_trigger(self._cancel)
            level = "observation" if reading.get("ok") else "error"
            self._log(self.phase, level, reading.get("detail") or "The e-nose step ended.")
            if save and reading.get("ok"):
                self._save_smell(bound, reading)
            return "ok"
        if self._cancel.is_set():
            return "stop"
        if self.enose.mode == "unavailable":
            failed = self.enose.baseline(self._cancel, immediate=True)
            self._log(self.phase, "error", failed["detail"])
            return "ok"
        if stage == "baseline":
            reading = self.enose.baseline(self._cancel, immediate=True)
        elif stage == "sample":
            reading = self.enose.sample(bound["object_id"], bound["name"], self._cancel, immediate=True)
        else:
            reading = self.enose.purge(self._cancel, immediate=True)
        if self._cancel.is_set():
            return "stop"
        level = "observation" if reading.get("ok") else "error"
        message = reading["detail"]
        if stage == "cleanup":
            message = f"Purge after the {bound['name']}. {reading['detail']}"
        self._log(self.phase, level, message)
        if save and reading.get("ok"):
            self._save_smell(bound, reading)
        if not reading.get("ok") and stage == "cleanup":
            return "fail"
        return "ok"

    def _ask_contents(self, selected: dict) -> bool:
        object_id = str(selected.get("object_id") or "")
        if not object_id or object_id in self._contents:
            return False
        if not self.planner.is_container(str(selected.get("name") or ""), str(selected.get("kind") or "")):
            return False
        self._contents_for = object_id
        self._container_ids.add(object_id)
        return True

    def _save_smell(self, bound: dict, reading: dict) -> None:
        if self.store is None:
            return
        object_id = str(bound.get("object_id") or "")
        saved = self.store.save(
            object_name=str(bound.get("name") or ""),
            object_id=object_id,
            is_container=object_id in self._container_ids,
            contents=self._contents.get(object_id, ""),
            channels=reading.get("channels") or [],
            source=str(reading.get("source") or self.enose.mode),
        )
        if saved.get("saved"):
            text = ", ".join(f"R{index} {float(saved.get(f'r{index}') or 0):.2f}" for index in range(8))
            inside = f" Inside: {saved['contents']}." if saved.get("is_container") else ""
            self._log("sampling", "observation", f"Saved the smell of the {bound['name']}.{inside} {text}.")
        else:
            self._log("sampling", "error", f"Could not save the smell of the {bound['name']}. {saved.get('error') or ''}".strip())

    def _place(self, step: dict) -> str:
        bound = self._require_bound(step)
        if bound is None:
            return "skip"
        destination = step.get("destination") or "original"
        picked = bound.get("picked_pose")
        if destination == "original" and picked:
            self._phase("placing")
            outcome = self._move(picked, bound["close_angle"], slow=False)
            if outcome != "ok":
                return outcome
            outcome = self._move(picked, self.cfg.gripper_open, slow=False)
            if outcome != "ok":
                return outcome
            zone_id = bound.get("zone")
            track = self.vision.tracks.get(bound["object_id"])
            if track is not None and zone_id:
                self.vision.place(bound["object_id"], zone_id)
            elif track is not None:
                track.held = False
            self._log("placing", "observation", f"Put the {bound['name']} back where it was picked up.")
            return "ok"
        if bound.get("aim") and destination == "original":
            self._phase("placing")
            pose = self._arm_pose(bound, "grasp")
            outcome = self._move(pose, bound["close_angle"], slow=False)
            if outcome != "ok":
                return outcome
            outcome = self._move(pose, self.cfg.gripper_open, slow=False)
            if outcome != "ok":
                return outcome
            self._log("placing", "observation", f"Commanded the gripper open where the {bound['name']} was aimed.")
            return "ok"
        if destination == "original":
            spec = self.cfg.objects.get(bound["object_id"])
            zone_id = spec.zone if spec else None
        else:
            zone_id = destination
        zone = self.cfg.zones.get(zone_id or "")
        if zone is None or not zone.reachable:
            self._log("placing", "error", "The place location has no taught pose inside the workspace. I am still holding the object.")
            return "fail"
        occupant = self.vision.occupant(zone.id, ignore=bound["object_id"])
        if occupant is not None:
            self._log(
                "placing",
                "error",
                f"The {zone.id} zone already holds the {occupant.spec.name}. "
                f"I will not set the {bound['name']} down there.",
            )
            return "fail"
        self._phase("placing")
        outcome = self._move(zone.approach.angles(), bound["close_angle"], slow=False)
        if outcome != "ok":
            return outcome
        outcome = self._move(zone.grasp.angles(), bound["close_angle"], slow=False)
        if outcome != "ok":
            return outcome
        outcome = self._move(zone.grasp.angles(), self.cfg.gripper_open, slow=False)
        if outcome != "ok":
            return outcome
        self.vision.place(bound["object_id"], zone.id)
        self._log("placing", "observation", f"Commanded the gripper open on {zone.id}. Pickup release is not force-checked.")
        return "ok"

    def _park(self) -> str:
        holding = [track for track in self.vision.tracks.values() if track.held]
        if holding:
            self._log(
                "complete",
                "info",
                f"The {holding[0].spec.name} is marked held from an older jaw run. Cylinder mode will not carry it.",
            )
        if self._cancel.is_set():
            return "stop"
        # Rest at the sketch's home angles, not whatever home the flashed board
        # still has stored. Base 90, shoulder 0, elbow 180, both wrists at
        # their home, and the cylinder parked sideways.
        return self._move(self.cfg.park.angles(), self._servo("park"), slow=False)

    def _sampling_position_problem(self, bound: dict) -> str | None:
        angles = self.motion.export()["angles"]
        servo = angles.get("cylinder")
        if servo is None or abs(float(servo) - self._servo("sample")) > 3:
            return "The cover is not at the sampling tilt, so odor sampling did not start."
        lowered = self._arm_pose(bound, "lower")
        for joint in ("shoulder", "elbow"):
            if angles.get(joint) is None or abs(float(angles[joint]) - float(lowered[joint])) > 8:
                return "The cover is not at the sampling position, so odor sampling did not start."
        return None

    def _park_if_safe(self) -> None:
        robot = self.motion.export()
        if robot["needs_status_sync"] or not robot["joints_known"]:
            self._log("blocked", "error", "I did not park. The last motion outcome is uncertain until status is synced.")
            return
        self._park()

    def _move(self, arm: dict, gripper: float, slow: bool, follow=None) -> str:
        if self._cancel.is_set():
            return "stop"
        result = self.motion.move_pose(arm, gripper, slow=slow, follow=follow)
        if result.commands and result.detail != "Already at that pose.":
            self.vision.invalidate("The arm moved, so the last camera observation is stale.")
            self._sync_arm()
        if result.interrupted or self._cancel.is_set():
            if self._descent_reason:
                return "abort"
            self._log("stopped", "error", result.detail or "Stopped.")
            return "stop"
        if result.uncertain:
            self._log("blocked", "error", result.detail + " The plan was cancelled and the command was not replayed.")
            self._cancel.set()
            return "abort"
        if not result.ok:
            self._log("blocked", "error", result.detail)
            return "abort"
        return "ok"

    def _dwell(self, seconds: float, stage: str) -> bool:
        """Smell-step dwell. The arm is not commanded. Stop ends the timer."""
        total = max(0.0, float(seconds))
        live_tcp = self.enose.mode == "hardware" and self.enose.uses_tcp()
        simulated = not live_tcp and (self.enose.mode == "mock" or self.motion.mode != "armed")
        names = {
            "baseline": ("Simulated baseline", "Baseline"),
            "sample": ("Simulated sampling", "Sampling"),
            "cleanup": ("Simulated cleanup", "Cleaning"),
        }
        simulated_label, live_label = names[stage]
        label = simulated_label if simulated else live_label

        def tick(remaining: float) -> None:
            shown = int(math.ceil(remaining - 1e-9))
            with self._lock:
                self.hold_total_s = total
                self.hold_remaining_s = shown
                self.hold_label = label
            self._touch()

        with self._lock:
            self.hold_total_s = total
            self.hold_remaining_s = int(math.ceil(total - 1e-9)) if total else 0
            self.hold_label = label
        self._touch()
        finished = self.motion.wait_still(total, tick)
        with self._lock:
            self.hold_remaining_s = None
            self.hold_label = ""
        self._touch()
        return finished

    def _resolve_live(self, step: dict) -> dict | None:
        object_id = step.get("object_id")
        if object_id:
            live = self._live_object(object_id)
            if live is not None:
                return self._bound_from_obs(live)
        description = (step.get("description") or "").strip()
        same_name = [
            item
            for item in self.vision.observations
            if not item.held and description and item.name.lower() == description.lower()
        ]
        if same_name:
            return self._bound_from_obs(same_name[0])
        pinned = self._pinned
        if pinned is not None and (
            (object_id and pinned.id == object_id) or (description and pinned.name.lower() == description.lower())
        ):
            return self._bound_from_obs(pinned)
        if object_id:
            return None
        if self.cfg.llm_enabled:
            chosen = self.planner.choose_seen(self._request or description, self.vision.observations)
            if chosen is not None:
                return self._bound_from_obs(chosen)
            return None
        hits = [
            item
            for item in self.vision.observations
            if not item.held and description and _words_fit(description, item)
        ]
        if len(hits) > 1 and len({item.name.lower() for item in hits}) == 1:
            return self._bound_from_obs(hits[0])
        if len(hits) > 1:
            answer = self._ask(
                f"Which {description} do you mean?",
                [{"id": item.id, "label": item.name} for item in hits],
            )
            if answer is None:
                return None
            chosen = next((item for item in hits if item.id == answer.get("object_id")), None)
            if chosen is None:
                text = (answer.get("text") or "").lower()
                chosen = next((item for item in hits if item.name in text or item.kind in text), None)
            if chosen is None:
                return None
            return self._bound_from_obs(chosen)
        if len(hits) == 1:
            return self._bound_from_obs(hits[0])
        return None

    def _bound_from_obs(self, obs) -> dict:
        spec = self.cfg.objects.get(obs.id)
        return {
            "object_id": obs.id,
            "name": obs.name,
            "zone": obs.zone,
            "table_x": obs.table_x if obs.table_x is not None else 0,
            "table_y": obs.table_y if obs.table_y is not None else 0,
            "localizable": bool(obs.localizable and obs.table_x is not None),
            "note": obs.localization_note,
            "bbox": list(obs.bbox) if obs.bbox else None,
            "aim": None,
            "close_angle": spec.close_angle if spec else grip_for_bbox(obs.bbox or [0, 0, 70, 70], self.cfg),
        }

    def _refresh_aim(self, bound: dict) -> None:
        if not bound.get("aim"):
            return
        live = self._live_object(bound["object_id"])
        if live is None or not live.bbox:
            return
        bound["bbox"] = list(live.bbox)
        bound["name"] = live.name
        bound["aim"] = aim_from_bbox(live.bbox, self.cfg)
        if self.cfg.objects.get(bound["object_id"]) is None:
            bound["close_angle"] = grip_for_bbox(live.bbox, self.cfg)

    def _cover_follow(self, bound: dict, kind: str):
        """Dry-run moves the joints together, so the cup turns and then drops straight down."""

        def current() -> dict:
            if bound.get("aim"):
                self._refresh_aim(bound)
            return self._arm_pose(bound, kind)

        return current

    def _heading(self, bound: dict) -> float:
        aim = bound.get("aim") or {}
        aimed = aim.get("approach") or aim.get("grasp")
        if aimed and "base" in aimed:
            return float(aimed["base"])
        return float(self.cfg.zones[bound["zone"]].approach.base)

    def _aim_follow(self, bound: dict, kind: str):
        if not bound.get("aim"):
            return None

        def current() -> dict:
            live = self._live_object(bound["object_id"])
            if live is not None and live.bbox:
                bound["bbox"] = list(live.bbox)
                bound["aim"] = aim_from_bbox(live.bbox, self.cfg)
                if self.cfg.objects.get(bound["object_id"]) is None:
                    bound["close_angle"] = grip_for_bbox(live.bbox, self.cfg)
            return self._arm_pose(bound, kind)

        return current

    def _covering_pose(self, bound: dict) -> tuple[dict, str]:
        """Rim endpoint of the straight drop. The opening is already facing down."""
        pose = self._arm_pose(bound, "lower")
        if self.cfg.tool.surface_calibrated:
            return pose, (
                f"vertical covering pose for the calibrated surface at {self.cfg.tool.surface_z_mm:g} mm"
            )
        return pose, "vertical covering pose. Surface height is not calibrated"

    def _arm_pose(self, bound: dict, kind: str) -> dict:
        if kind == "raise":
            # Lift the shoulder before the wrist moves. Moving the wrist while the
            # shoulder is still at the seal drives the cup down into the table.
            low_pose = self._arm_pose(bound, "lower")
            lifted = dict(low_pose)
            lifted["shoulder"] = float(self.cfg.transit_shoulder)
            lifted["elbow"] = float(self.cfg.park.elbow)
            lifted["wrist_vertical"] = float(self.cfg.park.wrist_vertical)
            return lifted
        if kind in {"approach", "align", "lower"}:
            low = kind == "lower"
            if not bound.get("zone"):
                point = target_point_mm(bound, self.cfg)
                if point is not None:
                    distance = math.hypot(point[0], point[1])
                    pose = cover_pose_at_distance(self._heading(bound), distance, low, self.cfg)
                else:
                    pose = vertical_cover_pose(self._heading(bound), low=low)
            else:
                pose = vertical_cover_pose(self._heading(bound), low=low)
            # Scale the calculated aim first. The cylinder offset is a fixed add after that.
            return apply_mouth_offset(apply_move_scale(pose, bound, self.cfg), self.cfg)
        source = {"align": "approach", "raise": "approach"}.get(kind, kind)
        aim = bound.get("aim") or {}
        if source in aim:
            pose = dict(aim[source])
        else:
            zone = self.cfg.zones[bound["zone"]]
            pose = getattr(zone, source).angles()
        if kind in {"approach", "align", "lower", "raise"}:
            return apply_mouth_offset(pose, self.cfg)
        return pose

    def _live_object(self, object_id: str):
        for item in self.vision.observations:
            if item.id == object_id:
                return item
        return None

    def _require_bound(self, step: dict) -> dict | None:
        return self._bounds().get(step.get("object_index"))

    def _bounds(self) -> dict:
        if not hasattr(self, "_bound_map"):
            self._bound_map = {}
        return self._bound_map

    def _ask(self, question: str, options: list[dict]) -> dict | None:
        with self._lock:
            self.status = "awaiting_clarification"
            self.clarification = {"question": question, "options": options}
        self._clarify.clear()
        self._touch()
        self._clarify.wait()
        if self._cancel.is_set():
            return None
        answer = self._clarify_value
        self._clarify_value = None
        with self._lock:
            self.clarification = None
            self.status = "running"
        self._touch()
        return answer

    def _refuse_if_too_far(self, bound: dict, step: dict) -> str | None:
        reason = target_reach_problem(bound, self.cfg)
        if not reason:
            return None
        self._bounds()[step["object_index"]] = bound
        self._phase("blocked")
        self._log("blocked", "error", reason)
        with self._lock:
            self.error = reason
        return "abort"

    def _remember(self, bound: dict) -> None:
        with self._lock:
            self.record["selected"] = {"id": bound["object_id"], "name": bound["name"]}
        self.vision.set_selected(bound["object_id"])

    def _sync_arm(self) -> None:
        angles = self.motion.export()["angles"]
        if all(angles.get(name) is not None for name in ARM_JOINTS):
            self.vision.arm_pose = {name: float(angles[name]) for name in ARM_JOINTS}

    def _phase_for(self, tool: str) -> None:
        mapping = {
            "scan": "scanning",
            "inspect": "scanning",
            "report_scene": "scanning",
            "locate": "target_found",
            "baseline_odor": "baselining",
            "approach": "approaching",
            "align": "aligning",
            "lower": "lowering",
            "sample_odor": "sampling",
            "cleanup_odor": "cleaning",
            "raise": "retracting",
            "tilt": "retracting",
            "park": "complete",
        }
        self._phase(mapping.get(tool, self.phase))

    def _phase(self, phase: str) -> None:
        with self._lock:
            if self.status != "stopped":
                self.phase = phase
        self._touch()

    def _log(self, phase: str, level: str, message: str) -> None:
        with self._lock:
            self._seq += 1
            self.timeline.append(
                {
                    "id": self._seq,
                    "ts": time.time(),
                    "phase": phase,
                    "level": level,
                    "message": message,
                }
            )
            if len(self.timeline) > 200:
                self.timeline = self.timeline[-200:]
        self._touch()

    def _running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def _touch(self) -> None:
        try:
            self.on_change()
        except Exception:
            pass


def _describe(items) -> str:
    if not items:
        return "The fresh frame shows no identifiable objects."
    bits = []
    for item in items:
        if item.uncertain:
            bits.append(f"{item.name} (uncertain)")
        elif item.held:
            bits.append(f"{item.name} is marked held from an older jaw run and was not moved")
        elif item.zone:
            bits.append(f"{item.name} at {item.zone}")
        else:
            bits.append(item.name)
    return "Seeing " + ", ".join(bits) + "."

"""Camera preview and LeRobot-style dataset recording support."""

from __future__ import annotations

from dataclasses import dataclass
import importlib
import json
from pathlib import Path
import shutil
import threading
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple
import zipfile

import numpy as np

from .teleop_core import TwistCommand


ImageShape = Tuple[int, int, int]
DEFAULT_STATE_NAMES = (
    "shoulder_pan_joint.pos",
    "shoulder_lift_joint.pos",
    "elbow_joint.pos",
    "wrist_1_joint.pos",
    "wrist_2_joint.pos",
    "wrist_3_joint.pos",
    "shoulder_pan_joint.vel",
    "shoulder_lift_joint.vel",
    "elbow_joint.vel",
    "wrist_1_joint.vel",
    "wrist_2_joint.vel",
    "wrist_3_joint.vel",
    "gripper.position",
)


@dataclass(frozen=True)
class CameraConfig:
    """Runtime settings for the preview camera."""

    device: str = "auto"
    width: int = 640
    height: int = 480
    fps: float = 30.0
    jpeg_quality: int = 82
    retry_interval: float = 1.0


@dataclass(frozen=True)
class RecorderConfig:
    """Runtime settings for the dataset recorder."""

    root: str = "/home/robot/quest_ur5e_ws/lerobot_datasets"
    repo_id: str = "local/quest3_ur5e"
    fps: float = 30.0
    robot_type: str = "ur5e_quest3_webxr"
    require_official_lerobot: bool = True


class CameraProvider:
    """Continuously read a USB/RealSense color stream and expose JPEG frames."""

    def __init__(self, config: CameraConfig, logger: Any) -> None:
        self.config = config
        self._logger = logger
        self._lock = threading.RLock()
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._jpeg: Optional[bytes] = None
        self._rgb: Optional[np.ndarray] = None
        self._source = ""
        self._last_error = ""

    def start(self) -> None:
        if self._thread is not None:
            return
        self._thread = threading.Thread(
            target=self._run, name="quest3-camera-provider", daemon=True
        )
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)

    @property
    def source(self) -> str:
        with self._lock:
            return self._source

    @property
    def last_error(self) -> str:
        with self._lock:
            return self._last_error

    def latest_jpeg(self) -> Optional[bytes]:
        with self._lock:
            return bytes(self._jpeg) if self._jpeg else None

    def snapshot_rgb(self) -> Optional[np.ndarray]:
        with self._lock:
            return None if self._rgb is None else self._rgb.copy()

    def _run(self) -> None:
        while not self._stop.is_set():
            capture = None
            source = ""
            try:
                capture, source = self._open_capture()
                if capture is None:
                    self._set_error("no camera device opened")
                    self._stop.wait(self.config.retry_interval)
                    continue
                self._set_source(source)
                self._logger.info(f"Camera preview opened: {source}")
                while not self._stop.is_set():
                    ok, frame = capture.read()
                    if not ok or frame is None:
                        raise RuntimeError("camera frame read failed")
                    self._store_frame(frame)
            except Exception as error:
                self._set_error(str(error))
                if source:
                    self._logger.warning(f"Camera preview lost ({source}): {error}")
                self._stop.wait(self.config.retry_interval)
            finally:
                if capture is not None:
                    capture.release()

    def _open_capture(self) -> Tuple[Any, str]:
        try:
            cv2 = importlib.import_module("cv2")
        except Exception as error:
            raise RuntimeError(f"OpenCV/cv2 is required for camera preview: {error}")

        best_capture = None
        best_source = ""
        best_score = -1.0
        for device in self._candidate_devices():
            capture = cv2.VideoCapture(device, cv2.CAP_V4L2)
            if not capture.isOpened():
                capture.release()
                continue
            capture.set(cv2.CAP_PROP_FRAME_WIDTH, self.config.width)
            capture.set(cv2.CAP_PROP_FRAME_HEIGHT, self.config.height)
            capture.set(cv2.CAP_PROP_FPS, self.config.fps)
            capture.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            score = -1.0
            for _ in range(8):
                ok, frame = capture.read()
                if ok and frame is not None:
                    score = max(score, _color_score(frame))
            if score >= 3.0:
                if best_capture is not None:
                    best_capture.release()
                return capture, f"{device} color_score={score:.1f}"
            if score > best_score:
                if best_capture is not None:
                    best_capture.release()
                best_capture = capture
                best_source = f"{device} color_score={score:.1f}"
                best_score = score
            else:
                capture.release()
        if best_capture is not None:
            return best_capture, best_source
        return None, ""

    def _candidate_devices(self) -> Sequence[Any]:
        if self.config.device and self.config.device != "auto":
            return (self.config.device,)
        preferred = [
            "/dev/video6",
            "/dev/video4",
            "/dev/video2",
            "/dev/video5",
            "/dev/video3",
            "/dev/video7",
            "/dev/video0",
        ]
        return [item for item in preferred if Path(item).exists()] + [6, 4, 2, 5, 3, 7, 0]

    def _store_frame(self, bgr: np.ndarray) -> None:
        cv2 = importlib.import_module("cv2")
        encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), int(self.config.jpeg_quality)]
        ok, encoded = cv2.imencode(".jpg", bgr, encode_param)
        if not ok:
            raise RuntimeError("jpeg encoding failed")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        with self._lock:
            self._jpeg = encoded.tobytes()
            self._rgb = rgb
            self._last_error = ""

    def _set_source(self, source: str) -> None:
        with self._lock:
            self._source = source
            self._last_error = ""

    def _set_error(self, error: str) -> None:
        with self._lock:
            self._last_error = error


class LeRobotRecorder:
    """Record controller, action, prompt, and camera frames into a dataset."""

    def __init__(
        self,
        recorder_config: RecorderConfig,
        camera_config: CameraConfig,
        logger: Any,
    ) -> None:
        self.config = recorder_config
        self.camera = CameraProvider(camera_config, logger)
        self._logger = logger
        self._lock = threading.RLock()
        self._dataset: Any = None
        self._backend = "not_loaded"
        self._root = str(Path(self.config.root).expanduser())
        self._repo_id = self.config.repo_id
        self._prompt = ""
        self._recording = False
        self._latest_robot_state: Optional[np.ndarray] = None
        self._latest_robot_state_at = 0.0
        self._last_sample_time = 0.0
        self._episode_frames = 0
        self._total_frames = 0
        self._saved_episodes = 0
        self._discarded_episodes = 0
        self._capture_session_active = False
        self._last_completed_episode_number = 0
        self._last_episode_result = ""
        self._episode_outcome = "unmarked"
        self._last_error = ""
        self.camera.start()

    def stop(self) -> None:
        with self._lock:
            self._recording = False
        self.camera.stop()

    def status(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "dataset_loaded": (
                    self._dataset is not None or self._backend == "local_jsonl"
                ),
                "backend": self._backend,
                "root": self._root,
                "repo_id": self._repo_id,
                "dataset_path": str(self._dataset_dir()),
                "prompt": self._prompt,
                "recording": self._recording,
                "episode_frames": self._episode_frames,
                "total_frames": self._total_frames,
                "saved_episodes": self._saved_episodes,
                "discarded_episodes": self._discarded_episodes,
                "capture_session_active": self._capture_session_active,
                "current_episode_index": self._current_episode_index(),
                "current_episode_number": self._current_episode_index() + 1,
                "last_completed_episode_number": self._last_completed_episode_number,
                "last_episode_result": self._last_episode_result,
                "episode_outcome": self._episode_outcome,
                "last_error": self._last_error,
                "video_files": self._video_file_count(),
                "image_cache_files": self._image_cache_file_count(),
                "robot_state_ready": self._latest_robot_state is not None,
                "robot_state_age": (
                    max(0.0, time.monotonic() - self._latest_robot_state_at)
                    if self._latest_robot_state is not None
                    else None
                ),
                "camera_available": self.camera.latest_jpeg() is not None,
                "camera_source": self.camera.source,
                "camera_error": self.camera.last_error,
            }

    def update_robot_state(self, values: Sequence[float]) -> None:
        if len(values) != len(DEFAULT_STATE_NAMES):
            self._logger.warning(
                f"Robot state length {len(values)} does not match "
                f"{len(DEFAULT_STATE_NAMES)}; ignoring state sample"
            )
            return
        with self._lock:
            self._latest_robot_state = np.asarray(values, dtype=np.float32)
            self._latest_robot_state_at = time.monotonic()

    def create_dataset(self, payload: Mapping[str, Any]) -> Dict[str, Any]:
        root = str(payload.get("root") or self._root)
        repo_id = str(payload.get("repo_id") or self._repo_id)
        prompt = str(payload.get("prompt") or self._prompt)
        with self._lock:
            self._root = root
            self._repo_id = repo_id
            self._prompt = prompt
            self._recording = False
            self._capture_session_active = False
            self._discarded_episodes = 0
            self._last_completed_episode_number = 0
            self._last_episode_result = ""
            self._episode_frames = 0
            self._episode_outcome = "unmarked"
            self._last_error = ""
            self._dataset = self._try_create_lerobot_dataset()
            if self._dataset is None:
                if self.config.require_official_lerobot:
                    raise RuntimeError(self._last_error)
                self._backend = "local_jsonl"
                self._dataset_dir().mkdir(parents=True, exist_ok=True)
                self._write_manifest()
            return self.status()

    def load_dataset(self, payload: Mapping[str, Any]) -> Dict[str, Any]:
        root = str(payload.get("root") or self._root)
        repo_id = str(payload.get("repo_id") or self._repo_id)
        prompt = str(payload.get("prompt") or self._prompt)
        with self._lock:
            self._root = root
            self._repo_id = repo_id
            self._prompt = prompt
            self._recording = False
            self._capture_session_active = False
            self._discarded_episodes = 0
            self._last_completed_episode_number = 0
            self._last_episode_result = ""
            self._episode_frames = 0
            self._episode_outcome = "unmarked"
            self._last_error = ""
            self._dataset = self._try_load_lerobot_dataset()
            if self._dataset is None:
                if self.config.require_official_lerobot:
                    raise RuntimeError(self._last_error)
                self._backend = "local_jsonl"
                self._dataset_dir().mkdir(parents=True, exist_ok=True)
                self._load_local_counts()
                self._write_manifest()
            return self.status()

    def start_recording(self, payload: Mapping[str, Any]) -> Dict[str, Any]:
        prompt = str(payload.get("prompt") or self._prompt)
        with self._lock:
            if self._dataset is None and self._backend != "local_jsonl":
                self._dataset = self._try_create_lerobot_dataset()
                if self._dataset is None:
                    if self.config.require_official_lerobot:
                        raise RuntimeError(self._last_error)
                    self._backend = "local_jsonl"
                    self._dataset_dir().mkdir(parents=True, exist_ok=True)
                    self._write_manifest()
            self._prompt = prompt
            self._recording = True
            self._capture_session_active = True
            self._episode_frames = 0
            self._episode_outcome = "unmarked"
            self._last_episode_result = ""
            self._last_sample_time = 0.0
            self._last_error = ""
            return self.status()

    def stop_recording(self) -> Dict[str, Any]:
        with self._lock:
            if self._episode_frames > 0:
                self._save_current_episode_locked()
            self._recording = False
            self._capture_session_active = False
            self._episode_frames = 0
            return self.status()

    def discard_episode(self) -> Dict[str, Any]:
        with self._lock:
            self._recording = False
            self._clear_lerobot_episode_buffer()
            self._episode_frames = 0
            self._discarded_episodes += 1
            self._last_completed_episode_number = self._current_episode_index()
            self._last_episode_result = "discarded"
            self._episode_outcome = "discarded"
            self._last_error = ""
            return self.status()

    def save_episode(self) -> Dict[str, Any]:
        with self._lock:
            if self._episode_frames <= 0:
                self._last_error = "no frames in current episode"
                return self.status()
            self._save_current_episode_locked()
            return self.status()

    def mark_episode(self, outcome: str) -> Dict[str, Any]:
        with self._lock:
            if outcome not in ("success", "fail"):
                self._last_error = "outcome must be success or fail"
            else:
                self._episode_outcome = outcome
                self._last_error = ""
            return self.status()

    def export_dataset(self) -> Dict[str, Any]:
        with self._lock:
            if self._episode_frames > 0:
                self._save_current_episode_locked()
            self._recording = False
            if self._dataset is not None:
                if not self._call_dataset_method("finalize"):
                    self._call_dataset_method("consolidate")
                self._sync_counts_from_dataset()
                self._validate_official_video_dataset()
            elif self._backend != "lerobot":
                self._write_manifest()
            dataset_dir = self._dataset_dir()
            if self._backend == "lerobot":
                archive_path = self._make_official_export_archive(dataset_dir)
            else:
                archive_base = dataset_dir.parent / f"{dataset_dir.name}_export"
                archive_path = shutil.make_archive(str(archive_base), "zip", dataset_dir)
            status = self.status()
            status["export_path"] = archive_path
            return status

    def _save_current_episode_locked(self) -> None:
        self._recording = False
        if self._dataset is not None:
            before = self._saved_episodes
            try:
                self._call_dataset_method("save_episode")
                self._sync_counts_from_dataset()
                if self._saved_episodes <= before:
                    raise RuntimeError("LeRobot save_episode did not increase episode count")
                self._validate_official_video_dataset()
            except Exception as error:
                self._last_error = f"save episode failed: {error}"
                raise
        else:
            self._write_episode_metadata()
            self._saved_episodes += 1
        self._last_completed_episode_number = self._saved_episodes + self._discarded_episodes
        self._last_episode_result = "saved"
        self._episode_frames = 0
        self._episode_outcome = "unmarked"
        self._last_error = ""
        if self._backend != "lerobot":
            self._write_manifest()

    def record_sample(
        self,
        packet: Mapping[str, Any],
        command: TwistCommand,
        gripper_closed: bool,
        gripper_position: Optional[int],
    ) -> None:
        now = time.monotonic()
        with self._lock:
            if not self._recording:
                return
            if now - self._last_sample_time < 1.0 / max(self.config.fps, 1.0):
                return
            if self._latest_robot_state is None:
                self._last_error = "waiting for UR5e /joint_states before recording"
                return
            if now - self._latest_robot_state_at > 0.5:
                self._last_error = "UR5e robot state is stale; recording paused"
                return
            self._last_sample_time = now
            frame_index = self._episode_frames
            episode_index = self._saved_episodes
            prompt = self._prompt
            backend = self._backend
            robot_state = self._latest_robot_state.copy()
        image = self.camera.snapshot_rgb()
        if image is None:
            image = np.zeros((480, 640, 3), dtype=np.uint8)
        if gripper_position is None:
            normalized_gripper = 1.0 if gripper_closed else 0.0
        else:
            normalized_gripper = max(0.0, min(1.0, float(gripper_position) / 255.0))
        frame = self._make_frame(
            command, robot_state, normalized_gripper, image
        )
        try:
            if backend == "local_jsonl":
                self._write_local_frame(episode_index, frame_index, frame, prompt)
            elif self._dataset is not None:
                self._add_lerobot_frame(frame, prompt)
            with self._lock:
                self._episode_frames += 1
                self._total_frames += 1
                self._last_error = ""
        except Exception as error:
            with self._lock:
                self._last_error = str(error)
                self._recording = False
            self._logger.error(f"LeRobot recording stopped: {error}")

    def _try_create_lerobot_dataset(self) -> Any:
        dataset_cls = self._lerobot_dataset_cls()
        if dataset_cls is None:
            self._backend = "missing_lerobot"
            self._last_error = (
                "official lerobot is not installed; install huggingface/lerobot "
                "to record LeRobot v3 data with data/, meta/ and videos/"
            )
            return None
        if self._official_info_path().exists():
            if self._existing_dataset_uses_video():
                if self._existing_video_dataset_is_unfinished_cache():
                    self._backup_incompatible_official_dataset("unfinished_video_cache")
                else:
                    return self._try_load_lerobot_dataset()
            else:
                self._backup_incompatible_official_dataset("image_storage")
        image_shape = self._current_image_shape()
        features = self._features(image_shape)
        root = Path(self._root).expanduser()
        stashed_root = self._stash_existing_root(root) if root.exists() else None
        kwargs = {
            "repo_id": self._repo_id,
            "root": self._root,
            "fps": self._lerobot_fps(),
            "robot_type": self.config.robot_type,
            "features": features,
            "use_videos": True,
            "image_writer_threads": 4,
            "vcodec": "libsvtav1",
            "batch_encoding_size": 1,
        }
        try:
            dataset = dataset_cls.create(**kwargs)
        except TypeError:
            if stashed_root is not None and root.exists():
                shutil.rmtree(root, ignore_errors=True)
            kwargs.pop("use_videos", None)
            try:
                dataset = dataset_cls.create(**kwargs)
            except Exception:
                if stashed_root is not None:
                    self._restore_stashed_root(
                        stashed_root, root, discard_created=True
                    )
                raise
        except Exception:
            if stashed_root is not None:
                self._restore_stashed_root(stashed_root, root, discard_created=True)
            raise
        if stashed_root is not None:
            self._restore_stashed_root(stashed_root, root, discard_created=False)
        self._backend = "lerobot"
        self._last_error = ""
        self._sync_counts_from_dataset(dataset)
        return dataset

    def _lerobot_fps(self) -> int:
        return max(1, int(round(float(self.config.fps))))

    @staticmethod
    def _new_temp_root(root: Path, label: str) -> Path:
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        for suffix in range(1000):
            candidate = root.parent / f".{root.name}_{label}_{timestamp}_{suffix:03d}"
            if not candidate.exists():
                return candidate
        raise RuntimeError(f"could not allocate temporary path near {root}")

    @staticmethod
    def _stash_existing_root(root: Path) -> Path:
        stash = LeRobotRecorder._new_temp_root(root, "existing")
        shutil.move(str(root), str(stash))
        return stash

    @staticmethod
    def _restore_stashed_root(stash: Path, root: Path, discard_created: bool) -> None:
        if discard_created:
            if root.exists():
                shutil.rmtree(root, ignore_errors=True)
            if stash.exists():
                shutil.move(str(stash), str(root))
            return
        root.mkdir(parents=True, exist_ok=True)
        conflict_dir: Optional[Path] = None
        for source in list(stash.iterdir()):
            target = root / source.name
            if target.exists():
                if conflict_dir is None:
                    conflict_dir = LeRobotRecorder._new_temp_root(root, "pre_lerobot")
                    conflict_dir.mkdir(parents=True, exist_ok=False)
                target = conflict_dir / source.name
            shutil.move(str(source), str(target))
        shutil.rmtree(stash, ignore_errors=True)

    def _try_load_lerobot_dataset(self) -> Any:
        dataset_cls = self._lerobot_dataset_cls()
        if dataset_cls is None:
            self._backend = "missing_lerobot"
            self._last_error = (
                "official lerobot is not installed; install huggingface/lerobot "
                "to resume LeRobot v3 recording"
            )
            return None
        if self._official_info_path().exists():
            if not self._existing_dataset_uses_video():
                self._backup_incompatible_official_dataset("image_storage")
                return self._try_create_lerobot_dataset()
            if self._existing_video_dataset_is_unfinished_cache():
                self._backup_incompatible_official_dataset("unfinished_video_cache")
                return self._try_create_lerobot_dataset()
        try:
            if hasattr(dataset_cls, "resume"):
                dataset = dataset_cls.resume(repo_id=self._repo_id, root=self._root)
            else:
                dataset = dataset_cls(repo_id=self._repo_id, root=self._root)
            if not hasattr(dataset, "add_frame"):
                self._last_error = "loaded LeRobotDataset is read-only in this version"
                return None
            self._backend = "lerobot"
            self._last_error = ""
            self._sync_counts_from_dataset(dataset)
            return dataset
        except Exception as error:
            self._last_error = str(error)
            return None

    @staticmethod
    def _lerobot_dataset_cls() -> Any:
        for module_name in (
            "lerobot.datasets.lerobot_dataset",
            "lerobot.common.datasets.lerobot_dataset",
        ):
            try:
                module = importlib.import_module(module_name)
                return getattr(module, "LeRobotDataset")
            except Exception:
                continue
        return None

    def _current_image_shape(self) -> ImageShape:
        image = self.camera.snapshot_rgb()
        if image is None:
            return (self.config_image_height, self.config_image_width, 3)
        height, width, channels = image.shape
        return (int(height), int(width), int(channels))

    @property
    def config_image_width(self) -> int:
        return int(self.camera.config.width)

    @property
    def config_image_height(self) -> int:
        return int(self.camera.config.height)

    @staticmethod
    def _features(image_shape: ImageShape) -> Dict[str, Dict[str, Any]]:
        return {
            "observation.images.realsense": {
                "dtype": "video",
                "shape": image_shape,
                "names": ["height", "width", "channels"],
            },
            "observation.state": {
                "dtype": "float32",
                "shape": (len(DEFAULT_STATE_NAMES),),
                "names": list(DEFAULT_STATE_NAMES),
            },
            "action": {
                "dtype": "float32",
                "shape": (6,),
                "names": ["vx", "vy", "vz", "wx", "wy", "wz"],
            },
        }

    @staticmethod
    def _make_frame(
        command: TwistCommand,
        robot_state: np.ndarray,
        gripper_position: float,
        image: np.ndarray,
    ) -> Dict[str, Any]:
        state_values = np.asarray(robot_state, dtype=np.float32).copy()
        state_values[-1] = float(gripper_position)
        action_values = list(command.linear) + list(command.angular)
        return {
            "observation.images.realsense": image,
            "observation.state": state_values,
            "action": np.asarray(action_values, dtype=np.float32),
        }

    def _add_lerobot_frame(self, frame: Dict[str, Any], prompt: str) -> None:
        frame_with_task = dict(frame)
        frame_with_task["task"] = prompt
        try:
            self._dataset.add_frame(frame_with_task)
        except TypeError:
            self._dataset.add_frame(frame, task=prompt)

    def _write_local_frame(
        self,
        episode_index: int,
        frame_index: int,
        frame: Mapping[str, Any],
        prompt: str,
    ) -> None:
        dataset_dir = self._dataset_dir()
        episode_dir = dataset_dir / "episodes" / f"episode_{episode_index:06d}"
        image_dir = episode_dir / "images"
        image_dir.mkdir(parents=True, exist_ok=True)
        image_path = image_dir / f"frame_{frame_index:06d}.jpg"
        self._write_rgb_jpeg(frame["observation.images.realsense"], image_path)
        row = {
            "frame_index": frame_index,
            "timestamp": time.time(),
            "prompt": prompt,
            "image": str(image_path.relative_to(dataset_dir)),
            "observation.state": _array_list(frame["observation.state"]),
            "action": _array_list(frame["action"]),
        }
        with (episode_dir / "data.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")

    @staticmethod
    def _write_rgb_jpeg(rgb: np.ndarray, path: Path) -> None:
        cv2 = importlib.import_module("cv2")
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        ok = cv2.imwrite(str(path), bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
        if not ok:
            raise RuntimeError(f"failed to write {path}")

    def _dataset_dir(self) -> Path:
        safe_repo = self._repo_id.replace("/", "__")
        if self._backend == "lerobot":
            if self._dataset is not None and hasattr(self._dataset, "root"):
                return Path(self._dataset.root).expanduser()
            return Path(self._root).expanduser()
        return Path(self._root).expanduser() / safe_repo

    def _video_file_count(self) -> int:
        videos = self._dataset_dir() / "videos" / "observation.images.realsense"
        if not videos.exists():
            return 0
        return sum(1 for _ in videos.rglob("*.mp4"))

    def _image_cache_file_count(self) -> int:
        images = self._dataset_dir() / "images" / "observation.images.realsense"
        if not images.exists():
            return 0
        return sum(1 for _ in images.rglob("*") if _.is_file())

    def _official_info_path(self) -> Path:
        return Path(self._root).expanduser() / "meta" / "info.json"

    def _existing_dataset_uses_video(self) -> bool:
        try:
            with self._official_info_path().open("r", encoding="utf-8") as stream:
                info = json.load(stream)
            feature = info.get("features", {}).get("observation.images.realsense", {})
            return feature.get("dtype") == "video"
        except Exception:
            return False

    def _existing_video_dataset_is_unfinished_cache(self) -> bool:
        root = Path(self._root).expanduser()
        videos = root / "videos" / "observation.images.realsense"
        images = root / "images" / "observation.images.realsense"
        episodes = root / "meta" / "episodes"
        if videos.exists() and any(videos.rglob("*.mp4")):
            return False
        if episodes.exists() and any(episodes.rglob("*.parquet")):
            return False
        if not images.exists() or not any(images.rglob("*")):
            return False
        try:
            with self._official_info_path().open("r", encoding="utf-8") as stream:
                info = json.load(stream)
            return int(info.get("total_episodes", 0)) == 0
        except Exception:
            return True

    def _backup_incompatible_official_dataset(self, reason: str) -> None:
        root = Path(self._root).expanduser()
        backup = root / f"legacy_{reason}_{time.strftime('%Y%m%d_%H%M%S')}"
        backup.mkdir(parents=True, exist_ok=False)
        moved = []
        for name in ("data", "meta", "images", "videos"):
            source = root / name
            if source.exists():
                shutil.move(str(source), str(backup / name))
                moved.append(name)
        self._logger.warning(
            f"Existing LeRobot dataset is incompatible ({reason}); "
            f"moved {moved} to {backup} and will create a video dataset."
        )

    def _write_manifest(self) -> None:
        dataset_dir = self._dataset_dir()
        dataset_dir.mkdir(parents=True, exist_ok=True)
        manifest = {
            "backend": self._backend,
            "repo_id": self._repo_id,
            "root": self._root,
            "fps": self.config.fps,
            "robot_type": self.config.robot_type,
            "total_frames": self._total_frames,
            "saved_episodes": self._saved_episodes,
            "updated_at": time.time(),
        }
        with (dataset_dir / "quest3_lerobot_manifest.json").open(
            "w", encoding="utf-8"
        ) as stream:
            json.dump(manifest, stream, indent=2, ensure_ascii=False)

    def _write_episode_metadata(self) -> None:
        dataset_dir = self._dataset_dir()
        dataset_dir.mkdir(parents=True, exist_ok=True)
        episode = {
            "episode_index": self._saved_episodes,
            "prompt": self._prompt,
            "outcome": self._episode_outcome,
            "frames": self._episode_frames,
            "saved_at": time.time(),
        }
        with (dataset_dir / "quest3_episode_outcomes.jsonl").open(
            "a", encoding="utf-8"
        ) as stream:
            stream.write(json.dumps(episode, ensure_ascii=False) + "\n")

    def _load_local_counts(self) -> None:
        outcomes = self._dataset_dir() / "quest3_episode_outcomes.jsonl"
        if not outcomes.exists():
            return
        with outcomes.open("r", encoding="utf-8") as stream:
            lines = [line for line in stream if line.strip()]
        self._saved_episodes = len(lines)

    def _call_dataset_method(self, name: str) -> bool:
        method = getattr(self._dataset, name, None)
        if method is None:
            return False
        method()
        return True

    def _sync_counts_from_dataset(self, dataset: Any = None) -> None:
        dataset = dataset if dataset is not None else self._dataset
        meta = getattr(dataset, "meta", None)
        if meta is None:
            return
        self._saved_episodes = int(getattr(meta, "total_episodes", self._saved_episodes))
        self._total_frames = int(getattr(meta, "total_frames", self._total_frames))

    def _current_episode_index(self) -> int:
        return self._saved_episodes + self._discarded_episodes

    def _validate_official_video_dataset(self) -> None:
        dataset_dir = self._dataset_dir()
        videos = dataset_dir / "videos" / "observation.images.realsense"
        if not videos.exists() or not any(videos.rglob("*.mp4")):
            raise RuntimeError(
                "official LeRobot dataset did not produce "
                "videos/observation.images.realsense/*.mp4"
            )

    @staticmethod
    def _make_official_export_archive(dataset_dir: Path) -> str:
        archive_path = dataset_dir.parent / f"{dataset_dir.name}_export.zip"
        with zipfile.ZipFile(archive_path, "w", zipfile.ZIP_DEFLATED) as archive:
            for dirname in ("data", "meta", "videos"):
                root = dataset_dir / dirname
                if not root.exists():
                    continue
                for path in root.rglob("*"):
                    if path.is_file():
                        archive.write(path, path.relative_to(dataset_dir))
        return str(archive_path)

    def _clear_lerobot_episode_buffer(self) -> None:
        if self._dataset is None:
            return
        for name in ("clear_episode_buffer", "clear_episode"):
            if self._call_dataset_method(name):
                return


def _array_list(value: Any) -> List[float]:
    if hasattr(value, "tolist"):
        return value.tolist()
    return list(value)


def _color_score(bgr: np.ndarray) -> float:
    if bgr.ndim != 3 or bgr.shape[2] < 3:
        return 0.0
    sample = bgr.astype(np.int16)
    blue = sample[:, :, 0]
    green = sample[:, :, 1]
    red = sample[:, :, 2]
    diff = (
        np.abs(red - green).mean()
        + np.abs(red - blue).mean()
        + np.abs(green - blue).mean()
    ) / 3.0
    return float(diff)

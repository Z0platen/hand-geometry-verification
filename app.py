"""Desktop launcher for combined hand verification."""

from dataclasses import dataclass
from datetime import datetime
import json
import math
import os
from pathlib import Path
import re
import secrets
import subprocess
import sys
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from multimodal import validate_reference
from palm_results import PalmResultsWindow

ROOT = Path(__file__).resolve().parent
CALIBRATION_FIELDS = (
    "schema_version", "descriptor_version", "geometry_feature_names", "palm_feature_size",
    "quality", "fusion", "thresholds",
)


def _calibration_signature(model):
    """Return the actual matcher settings needed for a reliable calibration comparison."""
    if not isinstance(model, dict) or any(field not in model for field in CALIBRATION_FIELDS):
        return None
    fusion = model.get("fusion")
    if not isinstance(fusion, dict) or not isinstance(fusion.get("weights"), dict):
        return None
    weights = fusion["weights"]
    if set(weights) != {"geometry", "palm"}:
        return None
    try:
        palm_weight = float(weights["palm"])
        geometry_weight = float(weights["geometry"])
        if not all(math.isfinite(weight) and 0 < weight < 1 for weight in (palm_weight, geometry_weight)):
            return None
        if not math.isclose(palm_weight + geometry_weight, 1.0, rel_tol=0, abs_tol=1e-12):
            return None
        calibration = {field: model[field] for field in CALIBRATION_FIELDS}
        if "palm_metric" in model:
            calibration["palm_metric"] = model["palm_metric"]
        validate_reference({**calibration, "reference_kind": "palm_geometry_calibration"})
        comparison = dict(calibration)
        comparison["fusion"] = {
            key: fusion[key] for key in ("geometry_scale", "palm_scale", "weights")
        }
        if "palm_metric" in model:
            metric = model["palm_metric"]
            comparison["palm_metric"] = {
                key: metric[key] for key in ("kind", "input_size", "output_size", "mean", "projection")
            }
        signature = json.dumps(
            comparison,
            sort_keys=True, allow_nan=False,
        )
    except (TypeError, ValueError, OverflowError):
        return None
    return signature, palm_weight, geometry_weight


def validate_profile_id(value, field="User ID"):
    if isinstance(value, str) and not value.strip():
        if field == "Actual person ID":
            raise ValueError("Enter the Actual person ID. Use the selected profile's ID if you are testing your own hand.")
        raise ValueError(f"Enter the {field}.")
    if not isinstance(value, str) or re.fullmatch(r"[A-Za-z0-9_-]{1,32}", value) is None:
        raise ValueError(f"{field} must contain 1–32 letters, numbers, underscores, or hyphens.")
    return value


def camera_index(value):
    text = str(value).strip()
    if not text or not text.isascii() or not text.isdecimal():
        raise ValueError("Camera must be a non-negative whole number, such as 0 or 1.")
    return int(text)


def condition_label(value):
    if not isinstance(value, str):
        raise ValueError("Enter a condition label, such as daylight or low_light.")
    value = value.strip()
    if not value or len(value) > 80 or not value.isprintable():
        raise ValueError("Condition must be 1–80 characters on one line.")
    return value


@dataclass(frozen=True)
class Profile:
    user_id: str
    model_path: Path | None
    sample_count: int | None
    session_count: int
    palm_model_path: Path | None = None
    calibration_status: str = "unknown"
    palm_weight: float | None = None
    geometry_weight: float | None = None


def list_profiles(captures_root, reference_path=None):
    """Read completed-session metadata only; never open biometric images."""
    captures_root = Path(captures_root).resolve()
    if not captures_root.is_dir():
        return []
    profiles = []
    try:
        reference = json.loads(Path(reference_path or ROOT / "configs" / "palm_reference.json").read_text(encoding="utf-8"))
        reference_signature = _calibration_signature(reference)
    except (OSError, UnicodeError, ValueError, TypeError):
        reference_signature = None
    for user_directory in sorted(captures_root.iterdir(), key=lambda path: path.name.casefold()):
        try:
            user_id = validate_profile_id(user_directory.name)
        except ValueError:
            continue
        if not user_directory.is_dir() or not user_directory.resolve().is_relative_to(captures_root):
            continue
        models = [
            path for path in user_directory.glob("*/model.json")
            if path.is_file() and path.resolve().is_relative_to(captures_root)
        ]
        palm_models = [path for path in user_directory.glob("*/palm_model.json")
                       if path.is_file() and path.resolve().is_relative_to(captures_root)]
        if not models and not palm_models:
            continue
        latest_geometry = max(models, key=lambda path: path.parent.name) if models else None
        latest_palm = max(palm_models, key=lambda path: path.parent.name) if palm_models else None
        latest = latest_palm or latest_geometry
        sample_count = None
        model = None
        try:
            model = json.loads(latest.read_text(encoding="utf-8"))
            count = model.get("enrollment_counts", {}).get(user_id) if isinstance(model, dict) else None
            if type(count) is int and count > 0:
                sample_count = count
        except (OSError, UnicodeError, ValueError, AttributeError):
            pass
        saved_signature = _calibration_signature(model)
        calibration_status = "unknown"
        palm_weight = geometry_weight = None
        if saved_signature is not None:
            _, palm_weight, geometry_weight = saved_signature
            if reference_signature is not None:
                calibration_status = "current" if saved_signature[0] == reference_signature[0] else "different"
        session_count = len({path.parent for path in models + palm_models})
        profiles.append(Profile(
            user_id, latest_geometry, sample_count, session_count, latest_palm,
            calibration_status, palm_weight, geometry_weight,
        ))
    return profiles


def build_command(
    action, user_id, *, camera="0", image_path=None, actual_id="",
    condition="standard", root=ROOT, executable=None, distance_cm="", scale="1.0",
):
    """Construct separate arguments; user-entered values never become shell code."""
    if action not in ("enroll", "live", "photo", "experiment"):
        raise ValueError(f"Unknown action: {action!r}.")
    root = Path(root).resolve()
    executable = str(Path(executable or sys.executable).resolve())
    user_id = validate_profile_id(user_id, "New user ID" if action == "enroll" else "Selected profile ID")
    command = [executable, str(root / "palm_demo.py"), f"--user={user_id}"]
    if action == "photo":
        if image_path is None or not Path(image_path).is_file():
            raise ValueError("Select an existing image file.")
        return command + ["--image", str(Path(image_path).resolve()), "--show"]

    command.extend(["--camera", str(camera_index(camera))])
    if action == "enroll":
        return command + ["--reenroll"]
    if action == "live":
        return command

    actual_id = validate_profile_id(actual_id, "Actual person ID")
    try:
        factor = float(scale)
    except (ValueError, TypeError) as error:
        raise ValueError("Input scale must be between 0.1 and 1.0.") from error
    if isinstance(scale, bool) or not math.isfinite(factor) or not 0.1 <= factor <= 1:
        raise ValueError("Input scale must be between 0.1 and 1.0.")
    command.extend([f"--actual={actual_id}", f"--condition={condition_label(condition)}", f"--scale={factor:g}"])
    if distance_cm is not None and str(distance_cm).strip():
        try:
            distance = float(distance_cm)
        except (ValueError, TypeError) as error:
            raise ValueError("Measured distance must be a positive number in centimeters.") from error
        if isinstance(distance_cm, bool) or not math.isfinite(distance) or distance <= 0:
            raise ValueError("Measured distance must be a positive number in centimeters.")
        command.append(f"--distance-cm={distance:g}")
    return command


@dataclass(frozen=True)
class RunResult:
    label: str
    returncode: int
    log_path: Path
    detail: str


def process_error_detail(text):
    lines = text.splitlines()
    prefixes = (
        "Verification error:", "Enrollment error:", "Experiment error:", "Palm study error:", "Dataset demo error:",
    )
    for line in reversed(lines):
        if line.startswith(prefixes):
            return line
    return "\n".join(lines[-12:])


class ChildRunner:
    """Start at most one child, then let the Tk event loop poll its result."""

    def __init__(self, root=ROOT):
        self.root = Path(root).resolve()
        self.process = None
        self.log_path = None
        self.label = None

    def start(self, command, label):
        if self.process is not None:
            raise ValueError("An action is already open. Close its window with Q or Esc first.")
        log_directory = self.root / "outputs" / "launcher"
        log_directory.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        log_path = log_directory / f"{stamp}-{secrets.token_hex(4)}.log"
        environment = {**os.environ, "PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8"}
        with log_path.open("xb") as log:
            log.write(f"{label}\n\n".encode("utf-8"))
            log.flush()
            try:
                process = subprocess.Popen(
                    command, cwd=self.root, shell=False,
                    stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                    env=environment,
                    creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
                )
            except OSError as error:
                log.write(f"Could not start process: {error}\n".encode("utf-8"))
                raise
        self.process = process
        self.log_path = log_path
        self.label = label
        return log_path

    def poll(self):
        if self.process is None:
            return None
        returncode = self.process.poll()
        if returncode is None:
            return None
        detail = ""
        try:
            with self.log_path.open("rb") as log:
                log.seek(0, os.SEEK_END)
                log.seek(max(0, log.tell() - 6000))
                detail = process_error_detail(log.read().decode("utf-8", errors="replace"))
        except OSError as error:
            detail = f"Could not read the process log: {error}"
        result = RunResult(self.label, returncode, self.log_path, detail)
        self.process = None
        self.log_path = None
        self.label = None
        return result


class Launcher:
    def __init__(self, window):
        self.window = window
        self.runner = ChildRunner()
        self.profiles = {}
        self.busy_controls = []
        self.profile_pickers = []
        self.selected = tk.StringVar()
        self.new_user = tk.StringVar()
        self.actual = tk.StringVar()
        self.condition = tk.StringVar(value="standard")
        self.distance = tk.StringVar()
        self.scale = tk.StringVar(value="1.0")
        self.camera = tk.StringVar(value="0")
        self.summary = tk.StringVar()
        self.status = tk.StringVar(value="Ready.")
        self.pending_enrollment = None
        self.results_window = None
        self.more_window = None
        self.add_window = None
        self.more_controls = []
        self.add_controls = []
        self.more_requirements = {}
        self.home_controls = {}
        window.title("Hand Verification")
        window.minsize(540, 380)
        window.geometry("620x400")
        window.protocol("WM_DELETE_WINDOW", self.close)

        body = ttk.Frame(window, padding=24)
        body.pack(fill="both", expand=True)
        ttk.Label(body, text="Hand Verification", font=("Segoe UI", 20, "bold")).pack(anchor="w")
        ttk.Label(body, text="Combines hand shape and palm texture in one check.").pack(anchor="w", pady=(4, 18))
        picker_row = ttk.Frame(body)
        picker_row.pack(fill="x")
        ttk.Label(picker_row, text="Profile").pack(side="left", padx=(0, 12))
        self.picker = ttk.Combobox(picker_row, textvariable=self.selected, state="readonly")
        self.picker.pack(side="left", fill="x", expand=True)
        self.picker.bind("<<ComboboxSelected>>", lambda _event: self.update_summary())
        self.profile_pickers.append(self.picker)
        ttk.Label(body, textvariable=self.summary, wraplength=520).pack(anchor="w", pady=(14, 12))
        actions = ttk.Frame(body)
        actions.pack(anchor="w")
        self.home_controls["start"] = self.add_button(actions, "Start camera", self.live)
        self.home_controls["start"].pack(side="left", padx=(0, 10))
        self.home_controls["add"] = self.add_button(actions, "Add person", self.open_add_person)
        self.home_controls["add"].pack(side="left", padx=(0, 10))
        self.home_controls["more"] = self.add_button(actions, "More…", self.open_more)
        self.home_controls["more"].pack(side="left")
        ttk.Label(body, textvariable=self.status, wraplength=520).pack(anchor="w", side="bottom", pady=(12, 0))
        self.refresh()
        window.after(250, self.poll)

    def add_button(self, parent, label, callback, *, group="home", requires=None):
        button = ttk.Button(parent, text=label, command=lambda: self.handle(callback))
        self.busy_controls.append(button)
        if group == "more":
            self.more_controls.append(button)
            self.more_requirements[button] = requires
        elif group == "add":
            self.add_controls.append(button)
        return button

    def add_entry(self, parent, label, variable, *, row, group="more"):
        ttk.Label(parent, text=label).grid(row=row, column=0, sticky="w", padx=(0, 12), pady=(8, 0))
        entry = ttk.Entry(parent, textvariable=variable)
        entry.grid(row=row, column=1, sticky="ew", pady=(8, 0))
        self.busy_controls.append(entry)
        (self.add_controls if group == "add" else self.more_controls).append(entry)
        return entry

    def _dialog(self, current, title, *, width=460, height=360):
        if current is not None:
            try:
                if current.winfo_exists():
                    current.deiconify()
                    current.lift()
                    return current
            except tk.TclError:
                pass
        dialog = tk.Toplevel(self.window)
        dialog.title(title)
        dialog.transient(self.window)
        dialog.minsize(420, 300)
        dialog.geometry(f"{width}x{height}+0+0")
        self.window.update_idletasks()
        dialog.update_idletasks()
        screen_width = dialog.winfo_screenwidth()
        screen_height = dialog.winfo_screenheight()
        # Tk geometry sizes describe the client area, while the window manager
        # places and clips the decorated outer frame. Estimate symmetric frame
        # margins from the client offset at +0+0 (conservative for bottom/right).
        inset_x = max(0, dialog.winfo_rootx() - dialog.winfo_x())
        inset_y = max(0, dialog.winfo_rooty() - dialog.winfo_y())
        client_x = self.window.winfo_rootx() + (self.window.winfo_width() - dialog.winfo_width()) // 2
        client_y = self.window.winfo_rooty() + (self.window.winfo_height() - dialog.winfo_height()) // 2
        x = client_x - inset_x
        y = client_y - inset_y
        outer_width = dialog.winfo_width() + 2 * inset_x
        outer_height = dialog.winfo_height() + 2 * inset_y
        x = max(0, min(x, max(0, screen_width - outer_width)))
        y = max(0, min(y, max(0, screen_height - outer_height)))
        dialog.geometry(f"+{x}+{y}")
        return dialog

    def open_add_person(self, *, reset_id=True):
        self.add_window = self._dialog(self.add_window, "Add person", width=430, height=200)
        if getattr(self, "add_content", None) is not None and self.add_content.winfo_exists():
            return
        if reset_id:
            self.new_user.set("")
        frame = ttk.Frame(self.add_window, padding=18)
        frame.pack(fill="both", expand=True)
        self.add_content = frame
        frame.columnconfigure(1, weight=1)
        self.add_entry(frame, "Person ID", self.new_user, row=0, group="add")
        ttk.Label(frame, text="The new enrollment is saved as a separate session.", wraplength=380).grid(
            row=1, column=0, columnspan=2, sticky="w", pady=(12, 10),
        )
        self.add_button(frame, "Enroll hand", self.enroll, group="add").grid(
            row=2, column=1, sticky="e",
        )
        self.add_window.protocol("WM_DELETE_WINDOW", self.close_add)
        self._update_control_states()

    def close_add(self):
        if self.add_window is not None:
            self.add_window.destroy()
        self.add_window = None
        self.add_content = None
        self.add_controls = []

    def open_more(self):
        self.more_window = self._dialog(self.more_window, "More options", width=560, height=540)
        self.more_window.minsize(520, 480)
        if getattr(self, "more_content", None) is not None and self.more_content.winfo_exists():
            return
        frame = ttk.Frame(self.more_window, padding=18)
        frame.pack(fill="both", expand=True)
        self.more_content = frame
        frame.columnconfigure(1, weight=1)
        self.add_entry(frame, "Camera index", self.camera, row=0)
        ttk.Label(frame, text="Actions").grid(row=1, column=0, sticky="w", pady=(14, 0))
        action_row = ttk.Frame(frame)
        action_row.grid(row=1, column=1, sticky="w", pady=(14, 0))
        self.add_button(action_row, "Choose photo", self.photo, group="more", requires="ready").pack(side="left", padx=(0, 8))
        self.add_button(action_row, "Update enrollment", self.prepare_update, group="more", requires="selected").pack(side="left")
        ttk.Separator(frame).grid(row=2, column=0, columnspan=2, sticky="ew", pady=14)
        ttk.Label(frame, text="Experiments").grid(row=3, column=0, sticky="w")
        row = 3
        for label, variable in (("Actual person ID", self.actual), ("Condition", self.condition),
                                ("Measured distance (cm, optional)", self.distance), ("Input scale", self.scale)):
            row += 1
            self.add_entry(frame, label, variable, row=row)
        row += 1
        buttons = ttk.Frame(frame)
        buttons.grid(row=row, column=1, sticky="w", pady=(12, 0))
        self.add_button(buttons, "Run experiment", self.experiment, group="more", requires="ready").pack(side="left", padx=(0, 8))
        self.add_button(buttons, "View results", self.show_results, group="more").pack(side="left")
        row += 1
        self.calibration = tk.StringVar()
        ttk.Label(frame, textvariable=self.calibration, wraplength=500).grid(
            row=row, column=0, columnspan=2, sticky="w", pady=(14, 0),
        )
        self.more_window.protocol("WM_DELETE_WINDOW", self.close_more)
        self.update_summary()
        self._update_control_states()

    def close_more(self):
        if self.more_window is not None:
            self.more_window.destroy()
        self.more_window = None
        self.more_content = None
        self.more_controls = []
        self.more_requirements = {}

    def refresh(self):
        try:
            self.profiles = {profile.user_id: profile for profile in list_profiles(ROOT / "captures")}
        except OSError as error:
            messagebox.showerror("Could not list profiles", str(error), parent=self.window)
            return
        for picker in self.profile_pickers:
            picker["values"] = tuple(self.profiles)
        if self.selected.get() not in self.profiles:
            self.selected.set(next(iter(self.profiles)) if len(self.profiles) == 1 else "")
        self.update_summary()

    def update_summary(self):
        profile = self.profiles.get(self.selected.get())
        if profile is None:
            message = "Add a person to create your first profile." if not self.profiles else "Choose a profile to continue."
        elif profile.palm_model_path is None:
            message = "This profile needs an enrollment update. Choose More → Update enrollment."
        else:
            message = "Ready. Show your open right hand to the camera."
        self.summary.set(message)
        self._update_control_states()
        if hasattr(self, "calibration"):
            if profile is None:
                self.calibration.set("Select a profile to view its saved calibration details.")
            else:
                weights = "Calibration metadata: unknown."
                if profile.palm_weight is not None and profile.geometry_weight is not None:
                    label = {"current": "matches defaults", "different": "differs from defaults"}.get(
                        profile.calibration_status, "status unknown",
                    )
                    weights = f"Saved fusion: {profile.palm_weight:.0%} palm / {profile.geometry_weight:.0%} geometry; {label}."
                self.calibration.set(weights)

    def prepare_update(self):
        user_id = self.selected_user()
        self.new_user.set(user_id)
        self.open_add_person(reset_id=False)

    def selected_user(self, *, require_enrollment=False):
        profile = self.profiles.get(self.selected.get())
        if profile is None:
            raise ValueError("Choose a profile. If you have none, enroll a hand first.")
        if require_enrollment and profile.palm_model_path is None:
            raise ValueError("Update this profile under More → Update enrollment before using this action.")
        return profile.user_id

    def set_busy(self, busy):
        self.is_busy = busy
        self._update_control_states()

    def _update_control_states(self):
        busy = getattr(self, "is_busy", False)
        has_selection = self.selected.get() in self.profiles
        profile = self.profiles.get(self.selected.get())
        ready = bool(profile and profile.palm_model_path is not None)
        for picker in self.profile_pickers:
            picker.configure(state="disabled" if busy or not self.profiles else "readonly")
        for key, widget in self.home_controls.items():
            widget.configure(state="disabled" if busy or (key == "start" and not ready) else "normal")
        for widget in self.more_controls:
            requirement = self.more_requirements.get(widget)
            available = requirement is None or (requirement == "selected" and has_selection) or (requirement == "ready" and ready)
            widget.configure(state="normal" if available and not busy else "disabled")
        for widget in self.add_controls:
            widget.configure(state="disabled" if busy else "normal")

    def launch(self, action, label, user_id, **options):
        command = build_command(action, user_id, camera=self.camera.get(), **options)
        if not Path(command[1]).is_file():
            raise ValueError(f"Required script is missing: {command[1]}")
        self.runner.start(command, label)
        self.set_busy(True)
        self.status.set(f"{label} is open. Press Q or Esc in its window to return.")

    def handle(self, callback):
        try:
            callback()
        except (OSError, ValueError) as error:
            messagebox.showerror("Could not start action", str(error), parent=self.window)

    def enroll(self):
        def start():
            user_id = self.new_user.get().strip()
            previous = self.profiles.get(user_id)
            self.launch("enroll", "Enrollment", user_id)
            self.pending_enrollment = (user_id, previous.palm_model_path if previous else None)
        start()

    def live(self):
        self.handle(lambda: self.launch("live", "Webcam verification", self.selected_user(require_enrollment=True)))

    def photo(self):
        def choose():
            user_id = self.selected_user(require_enrollment=True)
            path = filedialog.askopenfilename(
                parent=self.window, title="Choose a hand photo",
                filetypes=[("Images", "*.jpg *.jpeg *.png *.bmp *.tif *.tiff *.webp"), ("All files", "*.*")],
            )
            if path:
                self.launch("photo", "Photo verification", user_id, image_path=path)
        self.handle(choose)

    def experiment(self):
        self.handle(lambda: self.launch(
            "experiment", "Experiment", self.selected_user(require_enrollment=True),
            actual_id=self.actual.get().strip(), condition=self.condition.get(),
            distance_cm=self.distance.get(), scale=self.scale.get(),
        ))

    def show_results(self):
        if self.results_window is not None:
            try:
                if self.results_window.winfo_exists():
                    self.results_window.refresh()
                    self.results_window.deiconify()
                    self.results_window.lift()
                    return
            except tk.TclError:
                self.results_window = None
        self.results_window = PalmResultsWindow(self.window, ROOT / "outputs" / "palm_trials")

    def poll(self):
        result = self.runner.poll()
        if result is not None:
            self.set_busy(False)
            self.refresh()
            pending = self.pending_enrollment
            self.pending_enrollment = None
            if result.returncode == 0:
                self.status.set(f"{result.label} closed.")
                if pending is not None:
                    user_id, previous_path = pending
                    profile = self.profiles.get(user_id)
                    if profile and profile.palm_model_path and profile.palm_model_path != previous_path:
                        self.selected.set(user_id)
                        self.update_summary()
                        self.status.set(f"Enrollment saved for {user_id}.")
                        self.close_add()
                    else:
                        self.status.set("Enrollment closed before saving a new profile.")
            else:
                self.status.set(f"{result.label} stopped with exit code {result.returncode}. See the log in outputs/launcher.")
                messagebox.showerror(
                    f"{result.label} stopped",
                    f"Exit code: {result.returncode}\n\n{result.detail}\n\nFull log: {result.log_path}",
                    parent=self.window,
                )
        self.window.after(250, self.poll)

    def close(self):
        if self.runner.process is not None:
            messagebox.showinfo("Action still open", "Close the camera or photo window with Q or Esc first.", parent=self.window)
            return
        self.window.destroy()


def main():
    try:
        window = tk.Tk()
        Launcher(window)
        window.mainloop()
    except tk.TclError as error:
        print(f"Could not open the desktop launcher: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

from app import ChildRunner, Launcher, build_command, camera_index, condition_label, list_profiles, process_error_detail, validate_profile_id


class LauncherTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def make_session(self, user_id, session_id, count=10):
        directory = self.root / user_id / session_id
        directory.mkdir(parents=True)
        model = directory / "model.json"
        model.write_text(json.dumps({"enrollment_counts": {user_id: count}}), encoding="utf-8")
        return model

    def make_palm_session(self, user_id, session_id, *, changes=None):
        directory = self.root / user_id / session_id
        directory.mkdir(parents=True)
        reference_path = Path(__file__).resolve().parents[1] / "configs" / "palm_reference.json"
        model = json.loads(reference_path.read_text(encoding="utf-8"))
        model.pop("reference_kind")
        if changes:
            changes(model)
        model.update({"model_kind": "palm_geometry", "enrollment_counts": {user_id: 10}})
        path = directory / "palm_model.json"
        path.write_text(json.dumps(model), encoding="utf-8")
        return path

    def test_profiles_use_latest_completed_session_and_ignore_incomplete(self):
        self.make_session("P01", "20260101", 5)
        latest = self.make_session("P01", "20260201", 10)
        (self.root / "P01" / "20260301").mkdir()
        self.make_session("P02", "20260101", 7)
        self.make_session("invalid user", "20260101")
        profiles = list_profiles(self.root)
        self.assertEqual([profile.user_id for profile in profiles], ["P01", "P02"])
        self.assertEqual(profiles[0].model_path, latest)
        self.assertEqual(profiles[0].sample_count, 10)
        self.assertEqual(profiles[0].session_count, 2)
        self.assertEqual(list_profiles(self.root / "absent"), [])

    def test_unreadable_summary_does_not_hide_latest_profile(self):
        self.make_session("P01", "20260101")
        latest = self.make_session("P01", "20260201")
        latest.write_text("broken json", encoding="utf-8")
        profile, = list_profiles(self.root)
        self.assertEqual(profile.model_path, latest)
        self.assertIsNone(profile.sample_count)

    def test_palm_only_profile_is_listed_and_has_separate_model_path(self):
        directory = self.root / "palm_user" / "20261118-palm"
        directory.mkdir(parents=True)
        path = directory / "palm_model.json"
        path.write_text(json.dumps({"enrollment_counts": {"palm_user": 10}}), encoding="utf-8")
        profile, = list_profiles(self.root)
        self.assertIsNone(profile.model_path)
        self.assertEqual(profile.palm_model_path, path)
        self.assertEqual(profile.sample_count, 10)

    def test_profile_reports_current_saved_calibration_and_weights(self):
        self.make_palm_session("current", "session")
        profile, = list_profiles(self.root)
        self.assertEqual(profile.calibration_status, "current")
        self.assertAlmostEqual(profile.palm_weight, 0.95)
        self.assertAlmostEqual(profile.geometry_weight, 0.05)

    def test_profile_reports_a_different_complete_calibration(self):
        def use_historical_weights(model):
            model["fusion"]["weights"] = {"geometry": 0.25, "palm": 0.75}
        self.make_palm_session("different", "session", changes=use_historical_weights)
        profile, = list_profiles(self.root)
        self.assertEqual(profile.calibration_status, "different")
        self.assertAlmostEqual(profile.palm_weight, 0.75)

    def test_training_provenance_does_not_make_same_matcher_look_different(self):
        def change_provenance(model):
            model["palm_metric"]["training_samples"] += 1
            model["palm_metric"]["numpy_version"] = "synthetic"
            model["fusion"]["calibration_details"]["source_note"] = "synthetic"
        self.make_palm_session("same_matcher", "session", changes=change_provenance)
        profile, = list_profiles(self.root)
        self.assertEqual(profile.calibration_status, "current")

    def test_malformed_projection_is_unknown(self):
        def remove_projection(model):
            del model["palm_metric"]["projection"]
        self.make_palm_session("bad_projection", "session", changes=remove_projection)
        profile, = list_profiles(self.root)
        self.assertEqual(profile.calibration_status, "unknown")
        self.assertIsNone(profile.palm_weight)

    def test_missing_or_malformed_calibration_is_unknown(self):
        def remove_thresholds(model):
            del model["thresholds"]
        self.make_palm_session("missing", "session", changes=remove_thresholds)
        profile, = list_profiles(self.root)
        self.assertEqual(profile.calibration_status, "unknown")
        self.assertIsNone(profile.palm_weight)

    def test_experiment_preserves_declared_distance_scale_and_subject(self):
        command = build_command("experiment", "demo", actual_id="other", distance_cm="40", scale="0.5")
        self.assertIn("--distance-cm=40", command)
        self.assertIn("--scale=0.5", command)
        self.assertIn("--actual=other", command)
        self.assertNotIn("--reenroll", command)
        for changes in ({"distance_cm": "nan"}, {"distance_cm": "-10"}, {"scale": "0"}, {"scale": "2"}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                build_command("experiment", "demo", actual_id="other", **changes)

    def test_validation_rejects_path_ids_and_invalid_cameras(self):
        self.assertEqual(validate_profile_id("P01_demo-2"), "P01_demo-2")
        for value in ("", "../P01", "a/b", "a\\b", "two words", "üser", "x" * 33, None):
            with self.subTest(value=value), self.assertRaises(ValueError):
                validate_profile_id(value)
        self.assertEqual(camera_index(" 01 "), 1)
        for value in ("", "-1", "0.5", "camera0", True, "١", "1;echo bad"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                camera_index(value)
        for value in ("", "a\nb", "a\x00b", "a\x7fb", "x" * 81):
            with self.subTest(value=value), self.assertRaises(ValueError):
                condition_label(value)

    def test_all_workflows_launch_combined_demo(self):
        project = self.root / "project with spaces"
        image = self.root / "my photo.png"
        image.write_bytes(b"synthetic test file")
        prefix = [str(Path(sys.executable).resolve()), str(project / "palm_demo.py"), "--user=P01"]
        self.assertEqual(build_command("photo", "P01", image_path=image, root=project),
                         prefix + ["--image", str(image), "--show"])
        self.assertEqual(
            build_command("experiment", "P01", actual_id="P02", condition="low light", camera="1", root=project),
            prefix + ["--camera", "1", "--actual=P02", "--condition=low light", "--scale=1"],
        )
        self.assertEqual(build_command("enroll", "P01", root=project), prefix + ["--camera", "0", "--reenroll"])
        self.assertEqual(build_command("live", "P01", root=project), prefix + ["--camera", "0"])
        with self.assertRaises(ValueError):
            build_command("photo", "P01", image_path=self.root / "missing.png")

    def test_leading_hyphen_values_reach_real_child_profile_lookup(self):
        image = self.root / "synthetic.png"
        image.write_bytes(b"synthetic; file is not decoded without enrollment")
        commands = [
            build_command("photo", "-claimed", image_path=image),
            build_command("experiment", "-claimed", actual_id="-actual", condition="-far")
            + ["--image", str(image)],
        ]
        for command in commands:
            with self.subTest(command=command):
                result = subprocess.run(
                    command + ["--captures", str(self.root / "empty")],
                    capture_output=True, text=True, timeout=30,
                )
                self.assertEqual(result.returncode, 1, result.stderr)
                self.assertIn("Palm study error:", result.stderr)

    def test_verification_uses_selected_profile_independently_of_enrollment_entry(self):
        launcher = Launcher.__new__(Launcher)
        launcher.selected = Mock()
        launcher.selected.get.return_value = "claimed"
        launcher.new_user = Mock()
        launcher.new_user.get.return_value = "different_person"
        launcher.profiles = {"claimed": Mock(user_id="claimed", palm_model_path=Path("model.json"))}
        launcher.launch = Mock()
        launcher.live()
        launcher.launch.assert_called_once_with("live", "Webcam verification", "claimed")
        with patch("app.filedialog.askopenfilename", return_value="synthetic.png"):
            launcher.window = Mock()
            launcher.photo()
        launcher.launch.assert_called_with("photo", "Photo verification", "claimed", image_path="synthetic.png")

    def test_legacy_profile_requires_upgrade_for_photo_or_experiment(self):
        launcher = Launcher.__new__(Launcher)
        launcher.selected = Mock()
        launcher.selected.get.return_value = "legacy"
        launcher.window = Mock()
        launcher.profiles = {"legacy": Mock(user_id="legacy", palm_model_path=None)}
        self.assertEqual(launcher.selected_user(), "legacy")
        with self.assertRaisesRegex(ValueError, "Update this profile under More"):
            launcher.selected_user(require_enrollment=True)

    def test_live_cannot_start_from_a_legacy_geometry_profile(self):
        launcher = Launcher.__new__(Launcher)
        launcher.selected = Mock()
        launcher.selected.get.return_value = "legacy"
        launcher.window = Mock()
        launcher.profiles = {"legacy": Mock(user_id="legacy", palm_model_path=None)}
        launcher.launch = Mock()
        with patch("app.messagebox.showerror") as showerror:
            launcher.live()
        launcher.launch.assert_not_called()
        self.assertIn("Update this profile under More", showerror.call_args.args[1])

    def test_update_selected_profile_prefills_same_user_and_opens_explicit_dialog(self):
        launcher = Launcher.__new__(Launcher)
        launcher.selected = Mock()
        launcher.selected.get.return_value = "existing_user"
        launcher.new_user = Mock()
        launcher.open_add_person = Mock()
        launcher.profiles = {"existing_user": Mock(user_id="existing_user")}
        launcher.prepare_update()
        launcher.new_user.set.assert_called_once_with("existing_user")
        launcher.open_add_person.assert_called_once_with(reset_id=False)

    def test_refresh_autoselects_only_profile_and_preserves_or_clears_other_selection(self):
        class Variable:
            def __init__(self, value=""):
                self.value = value
            def get(self):
                return self.value
            def set(self, value):
                self.value = value

        class Picker:
            def __setitem__(self, key, value):
                pass

        launcher = Launcher.__new__(Launcher)
        launcher.selected = Variable()
        launcher.profile_pickers = [Picker()]
        launcher.update_summary = Mock()
        one = Mock(user_id="one")
        two = Mock(user_id="two")
        with patch("app.list_profiles", return_value=[one]):
            launcher.refresh()
        self.assertEqual(launcher.selected.get(), "one")
        with patch("app.list_profiles", return_value=[one, two]):
            launcher.refresh()
        self.assertEqual(launcher.selected.get(), "one")
        launcher.selected.set("missing")
        with patch("app.list_profiles", return_value=[one, two]):
            launcher.refresh()
        self.assertEqual(launcher.selected.get(), "")

    def test_primary_start_and_secondary_actions_follow_profile_prerequisites(self):
        class Variable:
            def __init__(self, value=""):
                self.value = value
            def get(self):
                return self.value

        class Widget:
            def __init__(self):
                self.options = {}
            def configure(self, **kwargs):
                self.options.update(kwargs)

        launcher = Launcher.__new__(Launcher)
        launcher.selected = Variable("legacy")
        launcher.profiles = {"legacy": Mock(user_id="legacy", palm_model_path=None)}
        launcher.is_busy = False
        launcher.profile_pickers = [Widget()]
        launcher.home_controls = {key: Widget() for key in ("start", "add", "more")}
        photo = Widget()
        update = Widget()
        results = Widget()
        launcher.more_controls = [photo, update, results]
        launcher.more_requirements = {photo: "ready", update: "selected", results: None}
        launcher.add_controls = [Widget()]
        launcher._update_control_states()
        self.assertEqual(launcher.home_controls["start"].options["state"], "disabled")
        self.assertEqual(photo.options["state"], "disabled")
        self.assertEqual(update.options["state"], "normal")
        self.assertEqual(results.options["state"], "normal")
        launcher.is_busy = True
        launcher._update_control_states()
        self.assertTrue(all(widget.options["state"] == "disabled" for widget in launcher.more_controls + launcher.add_controls))

    def test_secondary_window_is_centered_and_clamped_on_screen(self):
        import tkinter as tk
        try:
            root = tk.Tk()
        except tk.TclError as error:
            self.skipTest(f"Tk display unavailable: {error}")
        self.addCleanup(root.destroy)
        root.geometry("620x400+0+0")
        root.update_idletasks()
        launcher = Launcher.__new__(Launcher)
        launcher.window = root
        dialog = launcher._dialog(None, "More options", width=560, height=540)
        self.addCleanup(dialog.destroy)
        root.update()
        dialog.update_idletasks()
        self.assertGreaterEqual(dialog.winfo_rootx(), 0)
        self.assertGreaterEqual(dialog.winfo_rooty(), 0)
        dialog.destroy()

        screen_width = root.winfo_screenwidth()
        screen_height = root.winfo_screenheight()
        root.geometry(f"620x400+{screen_width - 620}+{screen_height - 400}")
        root.update()
        dialog = launcher._dialog(None, "More options", width=560, height=540)
        self.addCleanup(dialog.destroy)
        root.update()
        dialog.update_idletasks()
        inset_x = max(0, dialog.winfo_rootx() - dialog.winfo_x())
        inset_y = max(0, dialog.winfo_rooty() - dialog.winfo_y())
        self.assertGreaterEqual(dialog.winfo_x(), 0)
        self.assertGreaterEqual(dialog.winfo_y(), 0)
        self.assertLessEqual(dialog.winfo_x() + dialog.winfo_width() + 2 * inset_x, screen_width)
        self.assertLessEqual(dialog.winfo_y() + dialog.winfo_height() + 2 * inset_y, screen_height)

    def test_view_results_does_not_require_a_selected_profile(self):
        launcher = Launcher.__new__(Launcher)
        launcher.window = Mock()
        launcher.results_window = None
        with patch("app.PalmResultsWindow") as viewer:
            launcher.show_results()
        viewer.assert_called_once_with(launcher.window, Path(__file__).resolve().parents[1] / "outputs" / "palm_trials")

    def test_blank_identity_errors_name_the_required_field(self):
        with self.assertRaisesRegex(ValueError, "Enter the Actual person ID"):
            build_command("experiment", "musa", actual_id=" ")
        with self.assertRaisesRegex(ValueError, "Enter the New user ID"):
            build_command("enroll", "")

    def test_runner_allows_one_child_and_reports_logged_failure(self):
        runner = ChildRunner(self.root)
        child = Mock()
        child.poll.return_value = None
        with patch("app.subprocess.Popen", return_value=child) as popen:
            log_path = runner.start([sys.executable, "synthetic.py"], "Synthetic test")
            self.assertIsNone(runner.poll())
            with self.assertRaises(ValueError):
                runner.start([sys.executable, "other.py"], "Other")
            self.assertEqual(popen.call_count, 1)
            options = popen.call_args.kwargs
            self.assertFalse(options["shell"])
            self.assertEqual(options["cwd"], self.root)
            self.assertEqual(options["stderr"], subprocess.STDOUT)
        with log_path.open("a", encoding="utf-8") as log:
            log.write("Camera unavailable. Try camera 1.\n")
        child.poll.return_value = 1
        result = runner.poll()
        self.assertEqual(result.returncode, 1)
        self.assertIn("Camera unavailable", result.detail)
        self.assertEqual(result.log_path, log_path)
        self.assertIsNone(runner.process)
        self.assertIsNone(runner.poll())

    def test_spawn_failure_does_not_leave_runner_busy(self):
        runner = ChildRunner(self.root)
        with patch("app.subprocess.Popen", side_effect=OSError("cannot launch")):
            with self.assertRaisesRegex(OSError, "cannot launch"):
                runner.start([sys.executable, "synthetic.py"], "Synthetic test")
        self.assertIsNone(runner.process)
        log_path, = (self.root / "outputs" / "launcher").glob("*.log")
        self.assertIn("cannot launch", log_path.read_text(encoding="utf-8"))

    def test_error_popup_prefers_action_error_over_detector_warnings(self):
        detail = process_error_detail(
            "W0000 noisy detector warning\nVerification error: Could not open camera 0. Try --camera 1.\n"
        )
        self.assertEqual(detail, "Verification error: Could not open camera 0. Try --camera 1.")


if __name__ == "__main__":
    unittest.main()

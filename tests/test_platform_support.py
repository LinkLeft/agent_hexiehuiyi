"""Cross-platform install and runtime choices (Windows and Apple Silicon macOS)."""
import unittest
from pathlib import Path

from packaging.requirements import Requirement

from research_agent.conversion.evaluate import launch_browser

ROOT = Path(__file__).resolve().parent.parent
WINDOWS = {"sys_platform": "win32", "platform_system": "Windows", "platform_machine": "AMD64"}
MACOS = {"sys_platform": "darwin", "platform_system": "Darwin", "platform_machine": "arm64"}


def selected(lock, environment):
    """Pinned versions pip would install from a lock file in the given environment."""
    pins = {}
    for line in (ROOT/lock).read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        requirement = Requirement(line)
        if requirement.marker is None or requirement.marker.evaluate(environment):
            name = requirement.name.lower()
            if name in pins:
                raise AssertionError(f"{name} selected twice in {lock}")
            pins[name] = str(requirement.specifier)
    return pins


class LockFileTests(unittest.TestCase):
    def test_windows_only_and_macos_specific_pins(self):
        for lock in ("requirements.lock.txt", "requirements-knowledge-lock.txt"):
            self.assertIn("pywin32", selected(lock, WINDOWS))
            self.assertNotIn("pywin32", selected(lock, MACOS))
        windows = selected("requirements-knowledge-lock.txt", WINDOWS)
        macos = selected("requirements-knowledge-lock.txt", MACOS)
        # opencv 5.1.0.95 only ships macOS 15+ wheels; 5.0.0.93 also covers macOS 14.
        self.assertEqual(windows["opencv-python"], "==5.1.0.95")
        self.assertEqual(macos["opencv-python"], "==5.0.0.93")
        self.assertEqual(macos["opencv-python-headless"], "==5.0.0.93")
        self.assertEqual(set(windows) - {"pywin32"}, set(macos))


class BrowserLaunchTests(unittest.TestCase):
    def test_falls_back_to_bundled_chromium_without_edge(self):
        calls = []

        class Chromium:
            def launch(self, **options):
                calls.append(options)
                if options.get("channel") == "msedge":
                    raise RuntimeError("Edge is not installed")
                return "chromium"

        class Playwright:
            chromium = Chromium()

        self.assertEqual(launch_browser(Playwright()), "chromium")
        self.assertEqual(calls, [{"channel": "msedge", "headless": True}, {"headless": True}])


if __name__ == "__main__":
    unittest.main()

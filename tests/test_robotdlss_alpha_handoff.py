import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
import unittest

from scripts.finish_robotdlss_alpha_current import parse_proc_stat, retire_controller
from scripts.run_robotdlss_alpha_world69_switch_middle import PLAN
from scripts.run_robotdlss_alpha_world69_switch_nodes import validate_plan


class HandoffTests(unittest.TestCase):
    def test_exit_code_and_start_time_survive_spaces_in_process_name(self):
        fields = ['0'] * 50
        fields[0], fields[19], fields[49] = 'Z', '1234567', str(7 << 8)
        parsed = parse_proc_stat('123 (a process (with spaces)) ' + ' '.join(fields))
        self.assertEqual(parsed, dict(state='Z', start_ticks='1234567', wait_status=7 << 8))

    def test_incomplete_exit_status_is_rejected(self):
        with self.assertRaises(ValueError):
            parse_proc_stat('123 (probe) Z 1 2')

    def test_middle_plan_only_adds_unmeasured_counts(self):
        validate_plan(PLAN, {0, 8, 16, 17, 18, 20, 24, 32, 36, 40, 44, 48, 52, 56, 64, 72}, 75)
        self.assertEqual(sorted(n for group in PLAN.values() for n in group), [4, 12, 19, 22, 28])

    @unittest.skipUnless(sys.platform == 'linux', 'Linux process handoff')
    def test_holding_scheduler_preserves_child_and_prevents_next_launch(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            script = (
                'import pathlib,subprocess,sys\n'
                f'root=pathlib.Path({directory!r})\n'
                'p=subprocess.Popen([sys.executable,"-c","import time; time.sleep(.4)"])\n'
                '(root/"probe.pid").write_text(str(p.pid))\n'
                'p.wait()\n'
                '(root/"unexpected_next").write_text("launched")\n'
            )
            controller = subprocess.Popen([sys.executable, '-c', script], start_new_session=True)
            try:
                deadline = time.monotonic() + 5
                while not (root / 'probe.pid').exists():
                    self.assertLess(time.monotonic(), deadline)
                    time.sleep(.01)
                probe = int((root / 'probe.pid').read_text())
                os.kill(controller.pid, signal.SIGSTOP)
                control = parse_proc_stat(Path(f'/proc/{controller.pid}/stat').read_text())
                while control['state'] != 'T':
                    self.assertLess(time.monotonic(), deadline)
                    time.sleep(.01)
                    control = parse_proc_stat(Path(f'/proc/{controller.pid}/stat').read_text())
                while True:
                    state = parse_proc_stat(Path(f'/proc/{probe}/stat').read_text())
                    if state['state'] == 'Z':
                        break
                    self.assertLess(time.monotonic(), deadline)
                    time.sleep(.01)
                self.assertEqual(os.waitstatus_to_exitcode(state['wait_status']), 0)
                self.assertFalse((root / 'unexpected_next').exists())
                retire_controller(dict(controller_pid=controller.pid,
                                       controller_start_ticks=control['start_ticks']))
                self.assertEqual(controller.wait(timeout=5), -signal.SIGTERM)
                self.assertFalse((root / 'unexpected_next').exists())
            finally:
                if controller.poll() is None:
                    os.kill(controller.pid, signal.SIGKILL)
                    controller.wait(timeout=5)


if __name__ == '__main__':
    unittest.main()

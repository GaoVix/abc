"""A real terminal Ctrl+C/hangup must not reach a detached training process."""

import os
from pathlib import Path
import pty
import select
import shlex
import signal
import subprocess
import sys
import tempfile
import time
import unittest


REPO = Path(__file__).resolve().parents[1]


class H100JobIsolationTests(unittest.TestCase):
    def test_terminal_interrupt_and_close_preserve_training(self):
        with tempfile.TemporaryDirectory(prefix='abc-session-test-') as directory:
            root = Path(directory)
            ik = root/'ik';outputs=root/'outputs';outputs.mkdir()
            (ik/'real_sim_cape_cache').mkdir(parents=True)
            (ik/'real_sim_cape_cache/calibrated_sim_setup.json').write_text('{}')
            heartbeat=root/'heartbeat'
            worker=root/'worker.py'
            # torchrun installs SIGINT/SIGHUP handlers even after nohup. Do the
            # same here; ignoring these signals would hide the original bug.
            worker.write_text('''import signal,sys,time
from pathlib import Path
signal.signal(signal.SIGINT,signal.default_int_handler)
signal.signal(signal.SIGHUP,signal.default_int_handler)
signal.signal(signal.SIGTERM,lambda *_: sys.exit(0))
path=Path(sys.argv[1])
for i in range(600):
    path.write_text(str(i))
    print('WORKER_TICK',i,flush=True)
    time.sleep(.05)
''')
            launcher=root/'launcher.sh'
            launcher.write_text('#!/bin/sh\nexec '+shlex.join([sys.executable,str(worker),str(heartbeat)])+'\n')
            env=dict(os.environ,IK_H100_DIR=str(ik),IK_TRAIN_OUTPUT_BASE=str(outputs),
                     IK_TRAIN_LAUNCHER=str(launcher),PS1='ABC_TEST_PROMPT> ',PROMPT_COMMAND='')
            child,master=pty.fork()
            if child==0:
                os.execvpe('bash',['bash','--noprofile','--norc','-i'],env)
            job=None
            try:
                command=("bash <<'SESSION_TEST'\n"
                         +shlex.join(['bash',str(REPO/'scripts/start_h100_sim_train_20261212.sh')])+"\n"
                         +'tail -n 1 -f "$(cat '+shlex.quote(str(ik/'latest_training_submission.txt'))+')/train.log"\n'
                         +'SESSION_TEST\n')
                os.write(master,command.encode())
                text='';deadline=time.monotonic()+10
                while time.monotonic()<deadline and 'WORKER_TICK' not in text:
                    ready,_,_=select.select([master],[],[],.1)
                    if ready:text+=os.read(master,65536).decode(errors='replace')
                self.assertIn('WORKER_TICK',text,text)
                out=Path((ik/'latest_training_submission.txt').read_text().strip())
                job=int((out/'pid').read_text())
                foreground=os.tcgetpgrp(master)
                before=int(heartbeat.read_text())
                os.write(master,b'\x03')  # actual terminal-generated SIGINT
                time.sleep(.3)
                self.assertGreater(int(heartbeat.read_text()),before,
                                   'Ctrl+C stopped the background job: '+(out/'train.log').read_text())
                self.assertFalse((out/'exit_code').exists())
                self.assertEqual(os.getpgid(job),job)
                self.assertEqual(os.getsid(job),job)
                self.assertNotEqual(foreground,os.getpgid(job))
                # Closing the terminal must also leave the worker alive.
                before=int(heartbeat.read_text())
                os.close(master);master=None
                time.sleep(.3)
                self.assertGreater(int(heartbeat.read_text()),before)
                self.assertFalse((out/'exit_code').exists())
            finally:
                if master is not None:os.close(master)
                for pid in (job,child):
                    if pid is None:continue
                    try:
                        group=os.getpgid(pid)
                        if group!=os.getpgrp():os.killpg(group,signal.SIGTERM)
                    except ProcessLookupError:pass
                try:os.waitpid(child,0)
                except ChildProcessError:pass

    def test_detached_failure_records_exit_code(self):
        with tempfile.TemporaryDirectory(prefix='abc-session-exit-') as directory:
            root=Path(directory);(root/'real_sim_cape_cache').mkdir()
            (root/'real_sim_cape_cache/calibrated_sim_setup.json').write_text('{}')
            launcher=root/'fail.sh';launcher.write_text('echo deliberate-failure\nexit 23\n')
            env=dict(os.environ,IK_H100_DIR=str(root),IK_TRAIN_OUTPUT_BASE=str(root),IK_TRAIN_LAUNCHER=str(launcher))
            result=subprocess.run(['bash',str(REPO/'scripts/start_h100_sim_train_20261212.sh')],env=env,capture_output=True,text=True)
            self.assertEqual(result.returncode,0,result.stderr)
            out=Path((root/'latest_training_submission.txt').read_text().strip())
            deadline=time.monotonic()+5
            while time.monotonic()<deadline and not (out/'exit_code').exists():time.sleep(.05)
            self.assertEqual((out/'exit_code').read_text().strip(),'23')
            self.assertIn('deliberate-failure',(out/'train.log').read_text())


if __name__=='__main__':
    unittest.main()

from unittest.mock import MagicMock, patch

import pytest

from reframe.core.schedulers import lsf, pbs


@pytest.mark.parametrize('state,expected', [
    ('PROV', 'PENDING'), ('WAIT', 'PENDING'), ('UNKWN', 'UNKNOWN')
])
def test_lsf_live_states_are_not_completed(state, expected):
    sched = lsf.LsfJobScheduler.__new__(lsf.LsfJobScheduler)
    job = MagicMock(jobid='1', _completed=False)
    out = MagicMock(stdout=f'1 user {state} normal\n')
    with patch.object(lsf, '_run_strict', return_value=out):
        sched.poll(job)

    assert job._state == expected
    assert job._completed is False


def test_lsf_time_limit_under_a_minute():
    sched = lsf.LsfJobScheduler.__new__(lsf.LsfJobScheduler)
    sched._prefix, sched._sched_access_in_submit = '#BSUB', False
    job = MagicMock(time_limit=30, num_tasks=1, num_tasks_per_node=None,
                    num_cpus_per_task=None, sched_access=[], options=[],
                    cli_options=[], exclusive_access=False)
    assert '#BSUB -W 1' in sched.emit_preamble(job)


def test_pbs_negative_exit_status():
    sched = pbs.PbsJobScheduler.__new__(pbs.PbsJobScheduler)
    sched.log = lambda *args, **kwargs: None
    job = MagicMock(jobid='1.srv', cancelled=True, max_pending_time=None,
                    _exitcode=None, state='COMPLETED')
    info = 'Job Id: 1.srv\n    job_state = F\n    exit_status = -11\n'
    out = MagicMock(returncode=0, stdout=info)
    with patch.object(pbs.osext, 'run_command', return_value=out):
        sched.poll(job)

    assert job._exitcode == -11


def test_pbs_array_job_state_is_known():
    assert pbs.JOB_STATES['B'] == 'RUNNING'

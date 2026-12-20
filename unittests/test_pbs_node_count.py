from unittest.mock import MagicMock

import pytest

from reframe.core.schedulers.pbs import PbsJobScheduler


@pytest.mark.parametrize('num_tasks,nodes', [(2, 1), (4, 1), (5, 2), (8, 2)])
def test_node_count_rounds_up(num_tasks, nodes):
    sched = PbsJobScheduler.__new__(PbsJobScheduler)
    sched._prefix = '#PBS'
    sched._sched_access_in_submit = False
    job = MagicMock(num_tasks=num_tasks, num_tasks_per_node=4,
                    num_cpus_per_task=None, sched_access=[], options=[],
                    cli_options=[])
    assert f'select={nodes}:' in sched._emit_lselect_option(job)[0]

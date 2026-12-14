# Copyright 2026 g1_voice contributors

import os
import subprocess
import sys
import textwrap

PACKAGE_ROOT = os.path.join(os.path.dirname(__file__), '..')


def test_nodes_import_without_unitree_os_interfaces():
    """The voice pipeline must not require the unitree_os workspace."""
    code = textwrap.dedent("""
        import sys
        sys.modules['unitree_os_interfaces'] = None  # makes any import raise ImportError
        sys.path.insert(0, %r)
        from g1_voice import robot_state_node, unitree_gpt_observation_node
        assert robot_state_node.HAVE_INTERFACES is False
        assert unitree_gpt_observation_node.InteractionEvent is None
    """ % PACKAGE_ROOT)
    result = subprocess.run([sys.executable, '-c', code],
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    assert result.returncode == 0, result.stdout.decode()

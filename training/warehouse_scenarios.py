"""Extra diagnostic scenario; does not alter the registered RWARE benchmarks."""
import gymnasium as gym
import rware  # registers the source benchmark

# Four robots, four open requests, six shelves, two nearby delivery goals.
# Inherit individual sparse rewards, sensors, action set, and 500-step episodes.
def register_paper_env_if_needed(env_id):
    if env_id in {'rware-tiny-4ag-v1', 'rware-small-4ag-v1'}:
        import paper_env  # Pinned 2020 simulator; modern demos need no legacy dependencies.


base = gym.spec('rware-tiny-4ag-v2')
gym.register(id='rware-course-mini-4ag-v0', entry_point=base.entry_point,
             kwargs={**base.kwargs, 'layout': '.....\n.xxx.\n.g.g.\n.xxx.\n.....'})

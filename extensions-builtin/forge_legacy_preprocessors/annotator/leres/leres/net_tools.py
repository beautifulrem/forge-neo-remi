import importlib
from collections import OrderedDict


def get_func(func_name):
    if func_name == '':
        return None
    parts = func_name.split('.')
    if len(parts) == 1:
        return globals()[parts[0]]
    module_name = 'annotator.leres.leres.' + '.'.join(parts[:-1])
    module = importlib.import_module(module_name)
    return getattr(module, parts[-1])


def strip_prefix_if_present(state_dict, prefix):
    keys = sorted(state_dict.keys())
    if not all(key.startswith(prefix) for key in keys):
        return state_dict
    stripped_state_dict = OrderedDict()
    for key, value in state_dict.items():
        stripped_state_dict[key.replace(prefix, "")] = value
    return stripped_state_dict

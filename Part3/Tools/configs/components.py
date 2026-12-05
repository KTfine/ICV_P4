"""Translate independently switchable final components to native adapters."""
def settings(config):
    return config.get('method', {'name':'none'})

def enabled(config, name):
    method=settings(config)['name']
    return method in ('had_fusion','had_dropout') if name=='had_fusion' else method==name

from satoru.ops import parse_ops

SESSION_1 = """{"op": "entity", "id": "billing-api", "name": "billing-api", "type": "service", "aliases": ["the billing API"]}
{"op": "set", "entity": "billing-api", "attribute": "service port", "value": "8080", "source": "user"}
{"op": "entity", "id": "carts-db", "name": "carts-db", "type": "service", "aliases": []}
{"op": "link", "src": "billing-api", "relation": "reads from", "dst": "carts-db"}
{"op": "event", "text": "current branch: wip/retry", "kind": "state", "entity": "billing-api"}"""
SESSION_2 = '{"op": "set", "entity": "billing-api", "attribute": "service port", "value": "9090", "source": "user"}'


def ops(text):
    return parse_ops(text)

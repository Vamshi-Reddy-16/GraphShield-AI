from sdk.client import GraphShieldClient

client = GraphShieldClient()
workflow = client.start_investigation("acct-001", "What evidence supports this bounded investigation?")
print(client.investigation(workflow["workflow_id"]))

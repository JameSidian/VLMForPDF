import json, sys
from jsonschema import validate, exceptions

if len(sys.argv) != 3:
    print("Usage: python validate_schema.py <schema.json> <data.json>")
    sys.exit(1)

with open(sys.argv[1]) as f:
    schema = json.load(f)

with open(sys.argv[2]) as f:
    data = json.load(f)

try:
    validate(data, schema)
    print("VALID: data conforms to schema")
except exceptions.ValidationError as e:
    print("INVALID:", e)
    sys.exit(2)
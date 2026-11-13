"""Write the FastAPI schema. This constructs one local study and does not serve it."""

import json
from pathlib import Path

from admin_factory.api import create_app
from admin_factory.service import Service
from admin_factory.study import run_study


def main() -> None:
    target = Path("api") / "openapi.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    schema = create_app(Service(run_study())).openapi()
    target.write_text(json.dumps(schema, indent=2) + "\n", encoding="utf-8")
    print(target)


if __name__ == "__main__":
    main()

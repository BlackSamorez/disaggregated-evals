"""Run an ordinary Harbor job with disk backpressure before Docker setup."""

import asyncio
import shutil
import sys
from pathlib import Path

from harbor.job import Job
from harbor.models.job.config import JobConfig


async def main(config, reserve_gib):
    job = await Job.create(JobConfig.model_validate_json(config.read_text()))

    async def before_setup(event):
        while shutil.disk_usage("/").free < reserve_gib * 2**30:
            print("Waiting for free Docker disk space", flush=True)
            await asyncio.sleep(15)

    job.on_environment_started(before_setup)
    await job.run()


if __name__ == "__main__":
    asyncio.run(main(Path(sys.argv[1]), int(sys.argv[2])))

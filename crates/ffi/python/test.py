"""Source-tree entry point for the installed loader's integration checks."""
from bevy_zeroverse_dataloader.qualification import (
    TestChunkedDataset, TestMemoryUsage, TestPoseTensorization, benchmark, main,
)


if __name__ == "__main__":
    main()

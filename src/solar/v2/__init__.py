"""The modules that build the base version of the submission.

The settings live in `configs/v2/`. The modules use the official training set, the registered
external data and the test images through fully automatic steps only, and take no list of panels
or images. Fitted models (for example the linear heads of `solar.v2.head`) come in as files.
Modules here may import other `solar` modules only from `ALLOWED`, and no file here or in
`configs/v2/` may name anything in `FORBIDDEN_TEXT`.
"""

ALLOWED = frozenset(  # shared building blocks with no list of panels or images inside
    {
        "solar.data",
        "solar.evaluate",
        "solar.fusion",
        "solar.groupfolds",
        "solar.hotblob2",
        "solar.hotcnn",
        "solar.hotctx",  # RankNet's input channels (the linear heads' CNN)
        "solar.hotrank",  # RankNet's nets and image statistics (the linear heads' CNN)
        "solar.masksnap",
        "solar.postprocess",
        "solar.repro",
        "solar.seams",
        "solar.submit",
        "solar.yolo_baseline",
    }
)
FORBIDDEN_TEXT = (  # names that would bring in a list of panels or a frozen file
    "solar.listed",
    "solar.reading",
    "solar.readcnn",
    "batches.json",
    "ledger.csv",
    "hot_list",
    "--hot-list",
    "reports/",
    "submissions/v1.",
)

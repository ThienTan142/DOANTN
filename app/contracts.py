"""HTTP/worker response contracts, independent of PyTorch and training code."""
from typing import Literal
from pydantic import BaseModel,ConfigDict,Field

ModelId=Literal['model1','model2','model3']


class Contract(BaseModel):
    model_config=ConfigDict(extra='forbid',allow_inf_nan=False)


class WorkerResult(Contract):
    tokens:list[str]=Field(max_length=1200)
    inferenceMs:float=Field(ge=0)
    checkpointSha256:str
    device:Literal['cpu']
    checkpointEpochs:int|None=None


class Prediction(WorkerResult):
    id:str
    createdAt:str
    modelId:ModelId
    checkpointKind:Literal['best','latest']
    decoder:Literal['greedy','beam']
    filename:str
    sampleSha256:str
    frames:int
    glossText:str
    emptyPrediction:bool
    totalMs:float
    researchCheckpoint:Literal[True]


class SampleSummary(Contract):
    filename:str
    sha256:str
    format:Literal['features137','raw137','raw553']
    sourceSplit:Literal['demo','train','validation']
    frames:int
    landmarks:Literal[137]
    channels:Literal[7]
    fps:float|None
    validRatio:float
    partCoverage:dict[str,float]
    warnings:list[str]


class Preview(Contract):
    frameIndices:list[int]
    frames:list[list[list[float]]]


class Inspection(Contract):
    sample:SampleSummary
    preview:Preview


class Pagination(Contract):
    page:int
    pageSize:int
    totalItems:int


class History(Contract):
    items:list[Prediction]
    pagination:Pagination


class MetricRow(Contract):
    epoch:int
    train_loss:float
    train_wer:float
    val_wer:float
    val_ctc_loss_valid_only:float|None
    lr:float
    seconds:float
    peak_gpu_mib:float


class MetricSnapshot(Contract):
    modelId:ModelId
    source:Literal['local','imported','unavailable']
    sourceLabel:str
    updatedAt:str|None
    sha256:str|None=None
    rows:list[MetricRow]


class Training(Contract):
    models:list[MetricSnapshot]
    liveKaggle:Literal[False]
    testLocked:Literal[True]
    maxTotalEpochs:Literal[50]


class Checkpoint(Contract):
    present:bool
    bytes:int|None
    updatedAt:str|None


class Model(Contract):
    id:ModelId
    alias:str
    name:str
    parameters:int
    detail:str
    checkpoints:dict[str,Checkpoint]
    available:bool
    status:Literal['RESEARCH_CHECKPOINT']
    finalSelected:Literal[False]


class Models(Contract):
    items:list[Model]


class System(Contract):
    featureContract:str
    sourceRevision:str
    vocabularySize:int
    splitRows:dict[str,int]
    testLocked:Literal[True]
    maxTotalEpochs:Literal[50]
    effectiveBatch:Literal[16]
    liveKaggle:Literal[False]
    device:Literal['cpu']
    availableRamMb:int
    inferenceBusy:bool
    limits:dict[str,int]
    scope:Literal['keypoints_to_gloss']
    appVersion:str


class Deleted(Contract):
    deleted:bool


class Error(Contract):
    code:str
    message:str
    details:dict|None=None


class Failure(Contract):
    error:Error

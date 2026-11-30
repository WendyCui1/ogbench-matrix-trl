from agents.trl import TRLAgent
from agents.matrix_trl import MatrixTRLAgent
from agents.crl import CRLAgent
from agents.qrl import QRLAgent
from agents.gcfbc import GCFBCAgent
from agents.gciql import GCIQLAgent

agents = dict(
    trl=TRLAgent,
    matrix_trl=MatrixTRLAgent,
    crl=CRLAgent,
    qrl=QRLAgent,
    gcfbc=GCFBCAgent,
    gciql=GCIQLAgent,
)

from agents.crl import CRLAgent
from agents.diffusion_gcbc import DiffusionGCBCAgent
from agents.gcbc import GCBCAgent
from agents.gciql import GCIQLAgent
from agents.gcivl import GCIVLAgent
from agents.hiql import HIQLAgent
from agents.qrl import QRLAgent
from agents.sac import SACAgent
from agents.flow_gcbc import FlowGCBCAgent

agents = dict(
    crl=CRLAgent,
    diffusion_gcbc=DiffusionGCBCAgent,
    gcbc=GCBCAgent,
    gciql=GCIQLAgent,
    gcivl=GCIVLAgent,
    hiql=HIQLAgent,
    qrl=QRLAgent,
    sac=SACAgent,
    flow_gcbc=FlowGCBCAgent,
)

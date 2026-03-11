from enum import Enum


from utils.wm.gs_official_provider import GsReferernceProvider
from utils.wm.gs_optimised_provider import GsOptimisedProvider
from utils.wm.prc_provider import PrcProvider
from utils.wm.gs_chroma_provider import GsChromaProvider
from utils.wm.gspp_provider import GsPpProvider
from utils.wm.gspp_reference_provider import GsPpReferenceProvider
from utils.wm.t2s_provider import T2SProvider
from utils.wm.t2su_provider import T2SUProvider
from utils.wm.t2su_chroma_provider import T2SUChromaProvider
from utils.wm.t2su_dblookup_provider import T2SUDBLookupProvider
from utils.wm.t2su_randcheck_provider import T2SURandCheckProvider


class WmProviders(Enum):
    GSreference = GsReferernceProvider
    GSoptimised = GsOptimisedProvider
    PRC = PrcProvider
    GSchroma = GsChromaProvider
    GSpp = GsPpProvider
    GSppReference = GsPpReferenceProvider
    T2S = T2SProvider
    T2SU = T2SUProvider
    T2SUChroma = T2SUChromaProvider
    T2SUDB = T2SUDBLookupProvider
    T2SUrandcheck = T2SURandCheckProvider


"""A tiny in-memory document store used by the retriever.

Standing in for a real vector database / document index -- the point of
this project is the judge + GRPO plumbing downstream of retrieval, not
the retrieval algorithm itself.
"""

DOCUMENTS = {
    "doc-1": "The mitochondria is the organelle responsible for producing "
             "ATP through cellular respiration, often called the powerhouse "
             "of the cell.",
    "doc-2": "Photosynthesis converts light energy into chemical energy in "
             "the chloroplasts of plant cells, producing glucose and oxygen "
             "from carbon dioxide and water.",
    "doc-3": "The mitochondria has its own DNA, separate from the nucleus, "
             "which supports the endosymbiotic theory of its evolutionary "
             "origin as a free-living bacterium.",
    "doc-4": "Cellular respiration occurs in three main stages: glycolysis "
             "in the cytoplasm, the Krebs cycle, and the electron transport "
             "chain, both of the latter occurring in the mitochondria.",
    "doc-5": "Chloroplasts and mitochondria both have double membranes and "
             "their own ribosomes, features that distinguish them from most "
             "other organelles in eukaryotic cells.",
}

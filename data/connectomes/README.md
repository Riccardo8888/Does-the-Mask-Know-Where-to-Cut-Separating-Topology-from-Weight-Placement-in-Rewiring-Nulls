# data/connectomes

The adult structural connectomes of case study B: five subjects in `scale83/` and a cohort of 100
in `scale83_cohort100/`, in the 83-region Lausanne (Cammoun) parcellation. The file names carry
the atlas token `scale33`, which is the name of the 83-region scale, not a node count. Each
GraphML file is an undirected weighted graph. The edge weight used throughout is the attribute
`number_of_fibers` (streamline count). The scripts read each graph with
`networkx.to_numpy_array(G, weight="number_of_fibers")`, symmetrise it and zero the diagonal.

**Source and terms.** The graphs are a subset of the braingraph.org "High-Resolution Structural
Connectomes" database (Budapest Reference Connectome project), computed from imaging data of the
WU-Minn Human Connectome Project (HCP). The HCP Open Access Data Use Terms allow derived data to be
passed on only under the same terms (Term 4), so this repository holds only the file names and
their SHA-256 hashes, in `SHA256SUMS`. To put the graphs in place:

1. Open <https://braingraph.org/cms/download-pit-group-connectomes/>, accept the HCP data use
   terms, and under "HCP connectomes" download the 10x repeated and averaged set of 1064 brains
   (18 MB). The page lists this set as 86 nodes. The graphs hold the 83 regions. The download
   arrives as `repeated_10_scale_33.7z`.
2. From the repository root, run `python scripts/fetch_connectomes.py path/to/repeated_10_scale_33.7z`.
   Reading the .7z needs py7zr (`pip install py7zr`). A folder that holds the extracted release
   works without it.

The script copies the 100 graphs into `scale83_cohort100/` and the five into `scale83/`, and checks
every file against its hash. Anyone who uses the graphs must include the HCP acknowledgement and
cite the braingraph.org papers, as set out in [`DATA_TERMS.md`](DATA_TERMS.md). Do not attempt to
identify or contact the subjects, and follow your institution's rules for human-subjects data.

`scale83_cohort100/` holds the five in `scale83/` and 95 more drawn at random from the remaining
1,059 subjects of the 83-region set with `numpy.random.default_rng(2027)` (sorted file names;
`rng.choice(1059, 95, replace=False)`).

The full database (about a thousand subjects at each of five scales) is available from
<https://braingraph.org/>.

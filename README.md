# Zacharias Escalante

**Astrophysics PhD moving into data science.** I build pipelines and models for large, messy data. My PhD at Brown measured the faint light that fills galaxy clusters, which meant terabyte-scale survey images, catalogues of millions of objects, and code that had to run reliably on an HPC cluster. I'm now bringing that toolkit to data science.

<p align="center">
  <img src="https://raw.githubusercontent.com/Zescalante/Zescalante/output/cluster.webp" width="100%" alt="My GitHub repositories drawn as a galaxy cluster. Each galaxy is a repo, sized by how much work I put into it and coloured by how recently I committed. My dissertation pipeline, icl_pipe, sits at the centre.">
</p>
<p align="center"><sub>My GitHub, drawn as a galaxy cluster. Every galaxy is a repo, and each morning a real supernova from the previous night's sky lights up whichever one I worked on most recently. <a href="#how-to-read-the-cluster">How to read it</a></sub></p>

## What I work with

| | |
|---|---|
| **Languages & data** | Python (pandas, NumPy, scikit-learn), SQL (MySQL), Bash |
| **Machine learning** | Classification and regression: logistic regression, SVMs, k-NN, random forests, fully-connected and convolutional neural networks; transformers in PyTorch |
| **Causal inference** | DAG-based identification, fixed-effects designs, pre-trend and sensitivity checks |
| **Scale** | HPC pipelines over terabyte-scale imaging and catalogues of millions of objects |
| **Domain** | Observational cosmology: galaxy clusters, intracluster light, the LoVoCCS survey |

## Selected work

- **[icl_pipe](https://github.com/Zescalante/icl_pipe)**: my dissertation pipeline. It iteratively models and subtracts each cluster's brightest galaxy to isolate the intracluster light in LoVoCCS observations, propagates errors through every product, and was validated against independent studies. ([Dissertation](https://repository.library.brown.edu/studio/item/bdr:fntvtnsr/))
- **[Do Steam discounts drive lasting engagement?](https://github.com/Zescalante/steam-discount-causal)** *(in progress)*: a causal-inference study of whether discounts build lasting player engagement or just a temporary spike, with assumptions laid out in an explicit DAG and game and time fixed effects to block confounding paths.
- **[A GPT from scratch](https://github.com/Zescalante/neetcode-gpt)**: self-attention, transformer blocks, a BPE tokenizer, a KV cache and a training loop, each written by hand while working through the NeetCode ML course.
- **[Star/galaxy classification](https://github.com/Zescalante/DATA1030-Final-Project)**: end-to-end machine learning on a source catalogue from the Abell 3266 field: EDA, feature engineering, four tuned classifiers and a feature-importance analysis.
- **[Redshifts of lensed galaxies](https://github.com/jade-ducharme/PHYS2550-Final-Project)**: team project predicting the redshifts of galaxies lensed by clusters with fully-connected and 1D convolutional networks, benchmarked against photometric redshifts.
- **[Relational database design](https://github.com/Zescalante/DATA1050-SQL-Project)**: a normalised MySQL schema with queries, a stored procedure and a trigger.
- **[lovoccs_pipe](https://github.com/astroenglert/lovoccs_pipe)**: contributor to the LoVoCCS survey's DECam data-reduction pipeline.

## How to read the cluster

<details>
<summary>Every galaxy is one of my repos (click to expand)</summary>
<br>

| In the picture | What it means |
|---|---|
| Size | How much work I put in: my commits plus lines added |
| Colour | How recently I committed. Blue is active and red has been quiet for a while, just as real galaxies redden once they stop forming stars |
| Spiral | Sustained development over three weeks or more |
| Elliptical | A focused stretch of 10 to 20 days |
| Irregular | A short burst |
| Giant at the centre, wrapped in a diffuse glow | My flagship project, drawn as a brightest cluster galaxy with intracluster light: the thing my PhD measured |
| Tidal tail | A repo owned by someone else that I contributed to, falling into the cluster |
| Bright point with tick marks | A real supernova from last night, picked from the Vera C. Rubin Observatory's alert stream via the [Fink](https://fink-broker.org) broker (the nearest spectroscopically confirmed one when there is one), placed in the repo I touched most recently |

The galaxies are Sérsic light profiles (a double Sérsic for the central galaxy, with faint merger shells), convolved with a PSF and displayed with a Lupton asinh stretch. Every day a GitHub Action re-reads my commit history, asks Fink for the previous night's supernovae and redraws the image, so new work (and new explosions) show up on their own. The code is in [`scripts/`](scripts/) and the settings are in [`cluster.yml`](cluster.yml).

</details>

## Get in touch

Open to data science roles. Find me on [LinkedIn](https://www.linkedin.com/in/zacharias-escalante/).

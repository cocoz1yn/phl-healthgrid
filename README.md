# PHL HealthGrid

PHL HealthGrid is an interactive map for finding healthcare facilities in Philadelphia. Search by name, street, or ZIP code and filter by facility type, services, or ownership. Select a location to see its details and open directions in Google Maps.

The Tract Demographics page shows how population, age, health insurance coverage, vehicle access, and SEPTA travel time to primary care vary across the city. Select a census tract on the map to compare it with the median among populated Philadelphia tracts.

[Explore PHL HealthGrid](https://cocoz1yn.github.io/phl-healthgrid/)

[Read the project notebook](https://cocoz1yn.github.io/phl-healthgrid/phl_healthgrid_report.html)

## Python analysis

Open [PHL_HealthGrid_Python_Workflow.ipynb](PHL_HealthGrid_Python_Workflow.ipynb) to read the workflow and its saved charts. It covers data collection, APIs, provider web scraping, cleaning, spatial analysis, OLS, random forest, SHAP, and figure exports.

[PHL_HealthGrid_Python_Workflow.py](PHL_HealthGrid_Python_Workflow.py) contains the Python code with VS Code cell markers. Supporting Python modules are in [src/](src/), and [environment.yml](environment.yml) lists the environment dependencies.

To rerun the full analysis, use the original project folder with its `data/` and `outputs/` snapshots. Those input files are not bundled in this repository. The notebook includes saved results for review. Downloads, live scraping, route rebuilding, and forest refitting are controlled by switches in the setup section.

## Website code

The website's JavaScript, stylesheets, and exported map data are grouped in [website/](website/). The two HTML pages remain at the top level so the existing website addresses continue to work.

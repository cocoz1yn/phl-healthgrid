from .common import ACS_YEAR

CITY_API = ("https://services.arcgis.com/fLeGjb7u4uXqeF9q/arcgis/rest/services/"
            "Health_Centers/FeatureServer/0/query?where=1%3D1&outFields=%2A&outSR=4326&f=geojson")
CITY_CATALOG = "https://opendataphilly.org/datasets/health-centers/"
PASDA_CATALOG = "https://www.pasda.psu.edu/download/padoh/"
CMS_CATALOG = "https://data.cms.gov/provider-data/dataset/xubh-q36u"
CMS_META = "https://data.cms.gov/provider-data/api/1/metastore/schemas/dataset/items/xubh-q36u"
CMS_SNAPSHOT = ("https://data.cms.gov/provider-data/sites/default/files/resources/"
                "d3bf87c5505155f549d603688414f3c6_1793059553/Hospital_General_Information_2.csv")
HRSA_CATALOG = "https://data.hrsa.gov/data/download?titleFilter=Health+Center"
HRSA_CSV = "https://data.hrsa.gov/DataDownload/DD_Files/Health_Center_Service_Delivery_and_LookAlike_Sites.csv"
TIGER_CATALOG = "https://www.census.gov/geographies/mapping-files/time-series/geo/tiger-line-file.html"
TIGER_BASE = f"https://www2.census.gov/geo/tiger/TIGER{ACS_YEAR}"
GTFS = "https://www3.septa.org/developer/gtfs_public.zip"
OSM = "https://download.bbbike.org/osm/bbbike/Philadelphia/Philadelphia.osm.pbf"
ACS_EXPORT = ("https://api.censusreporter.org/1.0/data/download/acs2024_5yr"
              "?table_ids=B01003,B19013,B17001,B01001,B27001,B08201,B15003"
              "&geo_ids=140%7C05000US42101&format=csv")
CENSUS_API = f"https://api.census.gov/data/{ACS_YEAR}/acs/acs5"
DVRPC = "https://arcgis.dvrpc.org/portal/rest/services/structures/places/FeatureServer"
NPPES = "https://npiregistry.cms.hhs.gov/api/"
OVERTURE = "https://docs.overturemaps.org/getting-data/overturemaps-py/"

PASDA_FILES = [
    "DOH_Hospitals202511.zip",
    "DOH_CommunityMentalHealthCenters202509.zip",
    "DOH_StateHealthCenters202512.zip",
    "DOH_BirthCenters202609.zip",
    "DOH_PsychiatricResidentialTreatFacilities202512.zip",
]

DOWNLOADS = {
    "city": ("healthcare/health_centers.geojson", CITY_API),
    "hrsa": ("healthcare/Health_Center_Service_Delivery_and_LookAlike_Sites.csv", HRSA_CSV),
    "cms": ("healthcare/Hospital_General_Information_2.csv", CMS_SNAPSHOT),
    "tracts": (f"boundaries/tl_{ACS_YEAR}_42_tract.zip", f"{TIGER_BASE}/TRACT/tl_{ACS_YEAR}_42_tract.zip"),
    "city_boundary": (f"boundaries/tl_{ACS_YEAR}_42_place.zip", f"{TIGER_BASE}/PLACE/tl_{ACS_YEAR}_42_place.zip"),
    "gtfs": ("transportation/gtfs_public.zip", GTFS),
    "osm": ("transportation/Philadelphia.osm.pbf", OSM),
    "acs_export": ("census/acs2024_5yr_B01001_14000US42101014900.zip", ACS_EXPORT),
    **{f"pasda_{index}": (f"healthcare/{file}", PASDA_CATALOG + file)
       for index, file in enumerate(PASDA_FILES, 1)},
}


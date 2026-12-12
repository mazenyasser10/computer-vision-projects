"""Class names shared by every script.

We use the 10 tomato classes of PlantVillage. Short names are used in
plots and reports; the long names are the PlantVillage folder names.
"""

PLANTVILLAGE_FOLDERS = {
    "bacterial_spot": "Tomato___Bacterial_spot",
    "early_blight": "Tomato___Early_blight",
    "late_blight": "Tomato___Late_blight",
    "leaf_mold": "Tomato___Leaf_Mold",
    "septoria_leaf_spot": "Tomato___Septoria_leaf_spot",
    "spider_mites": "Tomato___Spider_mites Two-spotted_spider_mite",
    "target_spot": "Tomato___Target_Spot",
    "yellow_leaf_curl_virus": "Tomato___Tomato_Yellow_Leaf_Curl_Virus",
    "mosaic_virus": "Tomato___Tomato_mosaic_virus",
    "healthy": "Tomato___healthy",
}

CLASSES = list(PLANTVILLAGE_FOLDERS)

# PlantDoc (real-world photos collected from the internet) has 8 of the 10
# tomato classes. It has no spider-mite or target-spot class.
PLANTDOC_FOLDERS = {
    "bacterial_spot": "Tomato leaf bacterial spot",
    "early_blight": "Tomato Early blight leaf",
    "late_blight": "Tomato leaf late blight",
    "leaf_mold": "Tomato mold leaf",
    "septoria_leaf_spot": "Tomato Septoria leaf spot",
    "yellow_leaf_curl_virus": "Tomato leaf yellow virus",
    "mosaic_virus": "Tomato leaf mosaic virus",
    "healthy": "Tomato leaf",
}

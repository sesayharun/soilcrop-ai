CROP_PROFILES = {
    "rice": {"description": "A staple cereal crop that generally favours warm, humid conditions.", "soil": "Moist, fertile soils with dependable water availability.", "advice": "Confirm local water access, drainage and planting-season guidance before cultivation."},
    "maize": {"description": "A widely cultivated cereal used for food, feed and industry.", "soil": "Well-drained, fertile loam with balanced nutrients.", "advice": "Use locally recommended seed and verify planting time with an agricultural specialist."},
    "coffee": {"description": "A perennial crop grown for beans used to produce coffee beverages.", "soil": "Deep, well-drained, slightly acidic soil rich in organic matter.", "advice": "Consider elevation, shade, rainfall distribution and the locally suitable variety."},
    "jute": {"description": "A fibre crop valued for strong, biodegradable natural fibre.", "soil": "Fertile alluvial soil with warm and humid growing conditions.", "advice": "Plan for adequate moisture and confirm local harvesting and retting requirements."},
}

DEFAULT_PROFILE = {
    "description": "A crop class represented in the model's training dataset.",
    "soil": "Compare the recommendation with a laboratory soil assessment and local field conditions.",
    "advice": "Treat this result as decision support and confirm it with a qualified agricultural adviser.",
}


def get_crop_profile(crop_name):
    return CROP_PROFILES.get(crop_name.lower(), DEFAULT_PROFILE)


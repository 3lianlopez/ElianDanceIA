def build_social_caption(
    workflow_id: str,
    platform: str,
    title: str | None = None,
) -> str:
    if workflow_id == "tiktok_arc_raiders":
        description = (title or "").strip() or "Mis mejores momentos de ARC RAIDERS"
        hashtags = {
            "tiktok": "#ARCRaiders #Gaming #Gameplay #GamingHighlights",
            "youtube": "#ARCRaiders #Gaming #Shorts",
            "instagram": "#ARCRaiders #Gaming #Reels",
        }
    else:
        description = "Ritmo, energía y movimiento en un solo video. 💃🔥"
        hashtags = {
            "tiktok": "#Baile #Dance #DanceVideo #TikTokDance",
            "youtube": "#Baile #Dance #Shorts",
            "instagram": "#Baile #Dance #Reels",
        }

    platform_hashtags = hashtags.get(platform, hashtags["tiktok"])
    return f"{description}\n\n{platform_hashtags}"

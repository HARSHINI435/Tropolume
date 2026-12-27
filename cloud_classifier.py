"""Cloud type identification. Separate from the weather model (final.pt)."""
from ultralytics import YOLO

# Below this score the app says it cannot identify the cloud.
MIN_CONFIDENCE = 0.45

CLOUD_INFO = {
    "cirrus": ("Cirrus", "Thin, wispy, white streaks very high in the sky, made of ice crystals.",
               "Usually fair weather; thickening cirrus can signal a change within a day or so."),
    "cumulus": ("Cumulus", "Puffy, cotton-like heaps with flat bases and rounded tops.",
                "Typically fair weather, but tall, growing ones can bring showers."),
    "stratus": ("Stratus", "A low, smooth, grey sheet that covers the sky like raised fog.",
                "Overcast and dull, sometimes with drizzle."),
    "stratocumulus": ("Stratocumulus", "Low, lumpy grey-white patches or rolls, often with gaps between.",
                      "Mostly dry; occasionally light drizzle."),
    "altocumulus": ("Altocumulus", "Mid-level white or grey patches of small rounded clumps in rows or waves.",
                    "Often settled, but on a humid morning can precede afternoon thunderstorms."),
    "altostratus": ("Altostratus", "A mid-level grey or bluish veil through which the sun looks dim.",
                    "Often comes ahead of widespread, steady rain."),
    "cumulonimbus": ("Cumulonimbus", "A towering, dense cloud with a dark base and often a flat anvil top.",
                     "Thunderstorms: heavy rain, lightning, strong gusts and sometimes hail."),
    "nimbostratus": ("Nimbostratus", "A thick, dark grey, featureless layer that hides the sun.",
                     "Continuous rain or snow."),
}


class CloudClassifier:
    def __init__(self, weights):
        self.model = YOLO(weights)

    def _views(self, image):
        """The whole picture plus four overlapping regions."""
        w, h = image.size
        tw, th = int(w * 0.6), int(h * 0.6)
        tiles = [image.crop((x, y, x + tw, y + th))
                 for x in (0, w - tw) for y in (0, h - th)]
        return [image] + tiles

    def scores(self, image):
        """Return (combined scores, per-tile scores) as {class: probability}."""
        views = self._views(image.convert("RGB"))
        results = [self.model.predict(source=v, verbose=False)[0] for v in views]
        probs = [{self.model.names[i]: float(p) for i, p in enumerate(r.probs.data.tolist())}
                 for r in results]
        full, tiles = probs[0], probs[1:]
        combined = {n: 0.5 * full[n] + 0.5 * sum(t[n] for t in tiles) / len(tiles)
                    for n in full}
        return combined, tiles

    def identify(self, image):
        combined, tiles = self.scores(image)
        top = max(combined, key=combined.get)

        if top == "other" or combined[top] < MIN_CONFIDENCE:
            return {"identified": False}

        # Other types that clearly win in at least one region of the picture
        also = set()
        for tile in tiles:
            name = max(tile, key=tile.get)
            if name not in (top, "other") and tile[name] >= 0.6:
                also.add(name)

        name, appearance, weather = CLOUD_INFO[top]
        return {"identified": True, "name": name,
                "confidence": round(combined[top] * 100, 1),
                "appearance": appearance, "weather": weather,
                "also": [CLOUD_INFO[n][0] for n in sorted(also, key=combined.get, reverse=True)][:2]}

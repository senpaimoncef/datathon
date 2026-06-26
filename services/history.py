"""
Service d'historique des analyses.
Stocke les analyses précédentes en mémoire avec export possible.
"""
from typing import List, Dict, Optional
from datetime import datetime
import json
from pathlib import Path

HISTORY_FILE = Path("data/analysis_history.json")


class AnalysisRecord:
    """Représente une analyse unique dans l'historique."""

    def __init__(
        self,
        tweet: str,
        analyse: str,
        strategie: Optional[str] = None,
        messages: Optional[str] = None,
        mode: str = "simple",
        token_cost: float = 0.0,
    ):
        self.tweet = tweet
        self.analyse = analyse
        self.strategie = strategie
        self.messages = messages
        self.mode = mode
        self.token_cost = token_cost
        self.timestamp = datetime.now().isoformat()
        self.id = hash(f"{self.timestamp}{tweet[:50]}") % 1000000

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "tweet": self.tweet[:200],
            "analyse": self.analyse,
            "strategie": self.strategie,
            "messages": self.messages,
            "mode": self.mode,
            "token_cost": self.token_cost,
            "timestamp": self.timestamp,
        }


class AnalysisHistory:
    """Gère l'historique des analyses en mémoire."""

    def __init__(self, max_records: int = 50):
        self._records: List[AnalysisRecord] = []
        self.max_records = max_records
        self._load_from_disk()

    def add(self, record: AnalysisRecord) -> None:
        """Ajoute une analyse à l'historique."""
        self._records.insert(0, record)
        if len(self._records) > self.max_records:
            self._records = self._records[:self.max_records]
        self._save_to_disk()

    def get_all(self) -> List[dict]:
        """Retourne toutes les analyses."""
        return [r.to_dict() for r in self._records]

    def get_recent(self, n: int = 5) -> List[dict]:
        """Retourne les N analyses les plus récentes."""
        return [r.to_dict() for r in self._records[:n]]

    def get_by_id(self, analysis_id: int) -> Optional[dict]:
        """Retourne une analyse par son ID."""
        for r in self._records:
            if r.id == analysis_id:
                return r.to_dict()
        return None

    def clear(self) -> None:
        """Vide l'historique."""
        self._records = []
        self._save_to_disk()

    def get_stats(self) -> dict:
        """Statistiques sur l'historique."""
        if not self._records:
            return {"total": 0, "total_cost": 0, "avg_cost": 0}
        total_cost = sum(r.token_cost for r in self._records)
        return {
            "total": len(self._records),
            "total_cost": round(total_cost, 4),
            "avg_cost": round(total_cost / len(self._records), 4),
        }

    def _save_to_disk(self) -> None:
        """Sauvegarde l'historique sur disque."""
        try:
            HISTORY_FILE.parent.mkdir(exist_ok=True)
            with open(HISTORY_FILE, "w", encoding="utf-8") as f:
                json.dump(
                    [r.to_dict() for r in self._records],
                    f,
                    ensure_ascii=False,
                    indent=2,
                )
        except Exception:
            pass  # Silently fail - history is non-critical

    def _load_from_disk(self) -> None:
        """Charge l'historique depuis le disque."""
        try:
            if HISTORY_FILE.exists():
                with open(HISTORY_FILE, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    for item in data:
                        record = AnalysisRecord(
                            tweet=item.get("tweet", ""),
                            analyse=item.get("analyse", ""),
                            strategie=item.get("strategie"),
                            messages=item.get("messages"),
                            mode=item.get("mode", "simple"),
                            token_cost=item.get("token_cost", 0),
                        )
                        record.timestamp = item.get(
                            "timestamp", datetime.now().isoformat()
                        )
                        record.id = item.get("id", hash(record.timestamp) % 1000000)
                        self._records.append(record)
        except Exception:
            self._records = []


# Instance globale d'historique
history = AnalysisHistory()
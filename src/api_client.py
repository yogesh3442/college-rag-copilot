from typing import Any
import requests
from src.config import Settings


class APIClientError(Exception):
    """Raised when communication with the personal Render API fails."""


class PersonalAPIClient:
    """Client for interacting with the hosted FastAPI notes backend."""

    def __init__(self, settings: Settings, timeout: int = 60) -> None:
        self.base_url = settings.personal_api_url.rstrip("/")
        self.timeout = timeout
        self.session = requests.Session()
        self.session.headers.update({
            "Accept": "application/json",
            "Content-Type": "application/json",
            "X-API-Key": settings.personal_api_key,
        })

    def _handle_response(self, response: requests.Response) -> dict[str, Any]:
        if response.status_code == 401:
            raise APIClientError(
                "Unauthorized (401): Verify PERSONAL_API_KEY in .env matches Render."
            )
        if not response.ok:
            raise APIClientError(
                f"API returned status {response.status_code}: {response.text[:200]}"
            )
        try:
            data = response.json()
        except ValueError as exc:
            raise APIClientError("API returned invalid JSON.") from exc

        if not isinstance(data, dict):
            raise APIClientError("Unexpected response format from API.")
        return data

    def health_check(self) -> dict[str, Any]:
        """Verify the Render server is awake and reachable."""
        try:
            response = self.session.get(f"{self.base_url}/", timeout=self.timeout)
            return self._handle_response(response)
        except requests.exceptions.Timeout as exc:
            raise APIClientError(
                "Request timed out while waking the Render server. Try again."
            ) from exc
        except requests.exceptions.RequestException as exc:
            raise APIClientError(f"Network error reaching API: {exc}") from exc

    def get_notes(self) -> list[dict[str, Any]]:
        """Fetch all saved notes from GET /notes."""
        try:
            response = self.session.get(
                f"{self.base_url}/notes", timeout=self.timeout
            )
            data = self._handle_response(response)
            notes = data.get("notes", [])
            return notes if isinstance(notes, list) else []
        except requests.exceptions.Timeout as exc:
            raise APIClientError("Timed out while fetching notes from Render.") from exc
        except requests.exceptions.RequestException as exc:
            raise APIClientError(f"Network error fetching notes: {exc}") from exc

    def save_note(self, title: str, content: str) -> dict[str, Any]:
        """Save a new note to POST /notes using X-API-Key authentication."""
        clean_title = title.strip()
        clean_content = content.strip()
        if not clean_title or not clean_content:
            raise ValueError("Both note title and content must be non-empty.")

        payload = {"title": clean_title[:200], "content": clean_content}
        try:
            response = self.session.post(
                f"{self.base_url}/notes",
                json=payload,
                timeout=self.timeout,
            )
            return self._handle_response(response)
        except requests.exceptions.Timeout as exc:
            raise APIClientError(
                "Timed out while saving note to Render. Try again."
            ) from exc
        except requests.exceptions.RequestException as exc:
            raise APIClientError(f"Network error saving note: {exc}") from exc
        
# Change Summary: `docker-native-ocr-and-env`

- **ID:** `docker-native-ocr-and-env`
- **Status:** `completed`
- **Owner:** agent
- **Branch:** `fix/docker-native-ocr-and-env` (from `origin/main` `0e329d1`)
- **Goal:** Enable server-side C++20 native OCR (`POST /api/v1/submissions/recognize*`) inside the Linux Docker backend image and wire project-root `.env` into `backend/docker-compose.yml` so live Yandex AI task extraction (`POST /api/v1/constructor/scan-task*`) works out of the box.
- **Blocker:** *None*

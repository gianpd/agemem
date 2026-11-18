# Agemem API Image Upload Specification

**Version**: 1.0  
**Date**: 2026-04-20  
**Applicable Endpoints**: `/api/v1/chat`, `/api/v1/tenant/chat`

---

## 1. Overview

Agemem supports multi-modal chat requests that include both text and images. Images are passed as base64-encoded strings within the JSON request body, following the OpenAI/OpenRouter message format specification.

---

## 2. Request Schema

### 2.1 ChatRequest Fields

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `message` | `string` | Yes | The user's text message. Min length: 1 character. |
| `images` | `list[string]` | No | Optional list of base64-encoded images. Supports JPEG, PNG, WebP, GIF. Default: empty list. |

### 2.2 Image Encoding Formats

The `images` array accepts strings in two formats:

**Format A: Data URI (Recommended)**
```
data:image/jpeg;base64,<base64-encoded-image-data>
data:image/png;base64,<base64-encoded-image-data>
data:image/webp;base64,<base64-encoded-image-data>
data:image/gif;base64,<base64-encoded-image-data>
```

**Format B: Raw Base64 (JPEG assumed)**
```
<raw-base64-encoded-image-data>
```
When no MIME type prefix is provided, the system defaults to `image/jpeg`.

---

## 3. Endpoint Usage

### 3.1 Standard Chat Endpoint

**URL**: `POST /api/v1/chat`  
**Headers**:
- `Content-Type: application/json`
- `X-Agemem-User-ID: <user-identifier>` (optional, defaults to "default-user")

**Request Body**:
```json
{
  "message": "Analyze this construction site photo. What safety concerns do you see?",
  "images": [
    "data:image/jpeg;base64,/9j/4AAQSkZJRgABAQEASABIAAD..."
  ]
}
```

### 3.2 Tenant Chat Endpoint

**URL**: `POST /api/v1/tenant/chat`  
**Headers**:
- `Content-Type: application/json`
- `X-Agemem-Tenant-ID: <tenant-identifier>` (required)
- `X-Agemem-Org-ID: <org-identifier>` (optional, defaults to tenant_id)

**Request Body**:
```json
{
  "message": "Analyze this construction site photo. What safety concerns do you see?",
  "images": [
    "data:image/jpeg;base64,/9j/4AAQSkZJRgABAQEASABIAAD...",
    "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAABAAAA..."
  ]
}
```

---

## 4. Client Implementation Examples

### 4.1 Python (using httpx)

```python
import base64
import httpx

# Read and encode image
with open("construction_site.jpg", "rb") as f:
    image_bytes = f.read()
    image_b64 = base64.b64encode(image_bytes).decode("utf-8")

# Format as data URI
data_uri = f"data:image/jpeg;base64,{image_b64}"

# Make request
response = httpx.post(
    "http://localhost:8010/api/v1/tenant/chat",
    json={
        "message": "Analyze this construction site photo. What safety concerns do you see?",
        "images": [data_uri]
    },
    headers={
        "X-Agemem-Tenant-ID": "example-tenant",
        "X-Agemem-Org-ID": "tenant-user"
    }
)

result = response.json()
print(result["response"])  # LLM analysis of the image
```

### 4.2 JavaScript/TypeScript (using fetch)

```javascript
async function chatWithImage(imageFile, message) {
  // Read file as base64
  const arrayBuffer = await imageFile.arrayBuffer();
  const bytes = new Uint8Array(arrayBuffer);
  const base64 = btoa(bytes.reduce((data, byte) => data + String.fromCharCode(byte), ''));

  // Determine MIME type from file extension
  const mimeType = imageFile.name.endsWith('.png') ? 'image/png' :
                   imageFile.name.endsWith('.webp') ? 'image/webp' :
                   imageFile.name.endsWith('.gif') ? 'image/gif' :
                   'image/jpeg';

  const dataUri = `data:${mimeType};base64,${base64}`;

  const response = await fetch('http://localhost:8010/api/v1/chat', {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
      'X-Agemem-User-ID': 'my-user-id'
    },
    body: JSON.stringify({
      message: message,
      images: [dataUri]
    })
  });

  const result = await response.json();
  return result.response;
}

// Usage
const fileInput = document.getElementById('imageInput');
const file = fileInput.files[0];
const analysis = await chatWithImage(file, "What's in this image?");
```

### 4.3 cURL

```bash
# Encode image to base64
IMAGE_B64=$(base64 -w 0 construction_site.jpg)

# Make request
curl -X POST http://localhost:8010/api/v1/tenant/chat \
  -H "Content-Type: application/json" \
  -H "X-Agemem-Tenant-ID: example-tenant" \
  -H "X-Agemem-Org-ID: tenant-user" \
  -d "{
    \"message\": \"Analyze this construction site photo\",
    \"images\": [\"data:image/jpeg;base64,${IMAGE_B64}\"]
  }"
```

### 4.4 Go

```go
package main

import (
    "encoding/base64"
    "encoding/json"
    "fmt"
    "net/http"
    "os"
    "bytes"
)

type ChatRequest struct {
    Message string   `json:"message"`
    Images  []string `json:"images"`
}

type ChatResponse struct {
    Response string `json:"response"`
}

func main() {
    // Read image file
    imageBytes, err := os.ReadFile("construction_site.jpg")
    if err != nil {
        panic(err)
    }

    // Encode to base64
    imageB64 := base64.StdEncoding.EncodeToString(imageBytes)
    dataUri := fmt.Sprintf("data:image/jpeg;base64,%s", imageB64)

    // Build request
    reqBody := ChatRequest{
        Message: "Analyze this construction site photo",
        Images:  []string{dataUri},
    }

    jsonData, _ := json.Marshal(reqBody)

    // Send request
    req, _ := http.NewRequest("POST", "http://localhost:8010/api/v1/chat", bytes.NewBuffer(jsonData))
    req.Header.Set("Content-Type", "application/json")
    req.Header.Set("X-Agemem-User-ID", "my-user-id")

    client := &http.Client{}
    resp, err := client.Do(req)
    if err != nil {
        panic(err)
    }
    defer resp.Body.Close()

    var result ChatResponse
    json.NewDecoder(resp.Body).Decode(&result)
    fmt.Println(result.Response)
}
```

---

## 5. Response Schema

The response format is unchanged from text-only chat:

```json
{
  "response": "The LLM's text response analyzing the image...",
  "diagnostics": {
    "turn": 1,
    "stm_tokens": 1450,
    "stm_utilisation": 0.16,
    "stm_messages": 3,
    "ltm_entries": 12,
    "tool_calls": [],
    "memory_ops": [],
    "learning_score": 0.75,
    "latency_ms": 2450.5
  }
}
```

---

## 6. Constraints & Best Practices

### 6.1 Supported Image Formats
- JPEG/JPG
- PNG
- WebP
- GIF

### 6.2 Size Considerations
- There is no enforced size limit, but large images may:
  - Increase latency significantly
  - Hit model-specific token limits
  - Consume more memory
- Recommendation: Resize images to under 2MB before encoding

### 6.3 Multiple Images
- The `images` array supports multiple images per request
- Order is preserved: text appears first, then images in array order
- Example with multiple images:
```json
{
  "message": "Compare these two photos",
  "images": [
    "data:image/jpeg;base64,...",
    "data:image/jpeg;base64,..."
  ]
}
```

### 6.4 Backward Compatibility
- Omitting `images` or sending an empty array `[]` results in text-only chat
- Existing clients using only `message` field continue to work unchanged

---

## 7. Error Handling

| HTTP Status | Scenario |
|-------------|----------|
| 400 | Invalid image format (cannot decode base64) |
| 401 | Missing required headers (tenant-id) |
| 422 | Message field missing or empty |
| 500 | LLM processing error or internal failure |

Error responses follow the standard Agemem error format:
```json
{
  "detail": "Error message describing what went wrong"
}
```

---

## 8. Message Format Sent to LLM

Internally, Agemem converts the request to OpenAI-compatible multi-modal format:

```json
{
  "role": "user",
  "content": [
    {"type": "text", "text": "Analyze this construction site photo. What safety concerns do you see?"},
    {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,/9j/4AAQ..."}}
  ]
}
```

This format is compatible with:
- OpenAI GPT-4 Vision
- OpenRouter multi-modal models
- Anthropic Claude 3 (via OpenRouter)
- Other OpenAI-compatible endpoints

---

## 9. Complete Example: HTML Form Upload

```html
<!DOCTYPE html>
<html>
<head>
    <title>Agemem Image Chat</title>
</head>
<body>
    <h1>Upload Image to Agemem</h1>
    <form id="chatForm">
        <input type="file" id="imageInput" accept="image/*" required />
        <br><br>
        <textarea id="messageInput" placeholder="Your message..." required></textarea>
        <br><br>
        <button type="submit">Send</button>
    </form>
    <div id="response"></div>

    <script>
        document.getElementById('chatForm').addEventListener('submit', async (e) => {
            e.preventDefault();

            const file = document.getElementById('imageInput').files[0];
            const message = document.getElementById('messageInput').value;

            // Convert to base64
            const reader = new FileReader();
            reader.onload = async (event) => {
                const base64 = event.target.result.split(',')[1];
                const mimeType = file.type || 'image/jpeg';
                const dataUri = `data:${mimeType};base64,${base64}`;

                const response = await fetch('http://localhost:8010/api/v1/chat', {
                    method: 'POST',
                    headers: {
                        'Content-Type': 'application/json',
                        'X-Agemem-User-ID': 'web-user'
                    },
                    body: JSON.stringify({
                        message: message,
                        images: [dataUri]
                    })
                });

                const result = await response.json();
                document.getElementById('response').innerText = result.response;
            };
            reader.readAsDataURL(file);
        });
    </script>
</body>
</html>
```

---

## 10. Version History

| Version | Date | Changes |
|---------|------|---------|
| 1.0 | 2026-04-20 | Initial specification for multi-modal image support |

---

*For questions or issues, refer to the Agemem API documentation or contact the development team.*

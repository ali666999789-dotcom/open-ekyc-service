# Open eKYC Service

خدمة تحقق محلية مبنية باستخدام **FastAPI** و **Python 3.15** لتدقيق جودة صور الهوية والسيلفي، ومقارنة الوجوه، والتحقق من حركات الكاميرا (`liveness`)، وتقديم نتيجة موحدة وسهلة الاستخدام للأنظمة الخارجية مثل **Laravel**.

## المتطلبات
- **Python 3.15** (يُفضّل تشغيل الخدمة داخل بيئة افتراضية `.venv`).
- المكتبات المثبتة في `requirements.txt` (`fastapi`، `uvicorn`، `python-multipart`، `pillow`، `numpy`، `opencv-python`).

## التشغيل المحلي

1. إنشاء وتفعيل البيئة الافتراضية:
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
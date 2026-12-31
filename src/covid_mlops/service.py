
import mlflow
from covid_mlops.predict import predict
import os 
from dotenv import load_dotenv
import bentoml
from pathlib import Path
from bentoml.exceptions import InvalidArgument
from starlette.responses import JSONResponse
from starlette.middleware.base import BaseHTTPMiddleware
import jwt
from pydantic import BaseModel
from covid_mlops.auth import create_jwt_token
from mlflow import MlflowClient

load_dotenv()

JWT_SECRET_KEY = os.environ["JWT_SECRET_KEY"]
API_ADDRESS = os.environ["API_ADDRESS"]
JWT_ALGORITHM = "HS256"
USER : dict[str, str] = {
    os.environ["API_USERNAME"]: os.environ["API_PASSWORD"]
}
THRESHOLD=.5


class Credentials(BaseModel):
    username: str
    password: str


class JWTAuthMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request, call_next):
        if request.url.path.endswith("/predict"):
            token = request.headers.get("Authorization")
            if not token:
                return JSONResponse(status_code=401, content={"detail": "Missing authentication token"})
            try:
                token = token.split()[1]  # Bearer <token>
                payload = jwt.decode(token, JWT_SECRET_KEY, algorithms=[JWT_ALGORITHM])
            except jwt.ExpiredSignatureError:
                return JSONResponse(status_code=401, content={"detail": "Token has expired"})
            except (jwt.InvalidTokenError, IndexError):
                return JSONResponse(status_code=401, content={"detail": "Invalid token"})
            request.state.user = payload.get("sub")
        return await call_next(request)


@bentoml.service
class CovidService:
    def __init__(self):
        mlflow.set_tracking_uri(API_ADDRESS)   # 1. donner l'adresse
        client = MlflowClient()                # 2. créer le client, qui la retient
        # Résolution + chargement en 2 lignes
        mv = client.get_model_version_by_alias("covid-resnet50", "champion")
        self.model = mlflow.pytorch.load_model("models:/covid-resnet50@champion")
        self.model_version = mv.version   
        print("model loaded")
    @bentoml.api
    def predict(self, image: Path, mask: Path):
        try:
            prob = predict(self.model, image, mask)
            if prob >= THRESHOLD:
                prediction = "COVID"
            else:
                prediction = "NON COVID"
            
        except OSError:
            raise InvalidArgument("files are not images. Try with .png files")
        return {"covid_probability": prob, "prediction": prediction, "model_version": self.model_version}



@bentoml.service
class CovidPredictorService:
    model_service = bentoml.depends(CovidService)

    @bentoml.api(route="/login")
    def login(self, credentials: Credentials):
        if USER.get(credentials.username) == credentials.password:
            token = create_jwt_token(credentials.username)
            return {"token": token}
        return JSONResponse(status_code=401, content={"detail": "Invalid credentials"})

    @bentoml.api(route="/predict")
    def predict(self, image:Path, mask:Path):
        results = self.model_service.predict(image, mask)
        return results


CovidPredictorService.add_asgi_middleware(JWTAuthMiddleware)
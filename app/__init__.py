from flask import Flask, jsonify

from app.config import load_settings
from app.db import connect, ensure_indexes
from app.errors import AppError, ModelError
from app.services.embeddings import SentenceTransformerEmbedder
from app.services.rerank import CrossEncoderReranker


def create_app(test_config=None, mongo_client=None, embedder=None, reranker=None):
    """Create and configure the Flask application."""

    settings = load_settings()

    app = Flask(
        __name__,
        template_folder="templates",
        static_folder="../static"
    )

    app.config["SECRET_KEY"] = settings.secret_key
    app.config["SETTINGS"] = settings

    if test_config:
        app.config.update(test_config)

    # Connect to MongoDB.
    client = mongo_client or connect(settings.mongo_uri)
    database = client[settings.mongo_db]

    # Create the required database indexes.
    ensure_indexes(database)

    # Initialize the AI services.
    # Both services load their models only when first needed.
    embedding_service = embedder or SentenceTransformerEmbedder(settings)
    reranking_service = reranker or CrossEncoderReranker(settings)

    # Make services accessible to application routes.
    app.extensions["mongo_client"] = client
    app.extensions["db"] = database
    app.extensions["settings"] = settings
    app.extensions["embedder"] = embedding_service
    app.extensions["reranker"] = reranking_service

    # Handle application errors consistently.
    @app.errorhandler(AppError)
    def handle_app_error(error):
        response = {
            "success": False,
            "error": error.message
        }

        if error.fields:
            response["fields"] = error.fields

        return jsonify(response), error.status

    @app.errorhandler(ModelError)
    def handle_model_error(error):
        return jsonify({
            "success": False,
            "error": error.message
        }), 503

    # Register application routes.
    from app.routes import register_routes
    register_routes(app)

    return app

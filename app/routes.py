from datetime import datetime, timezone
from uuid import uuid4

from flask import jsonify, request, render_template

from pymongo.errors import DuplicateKeyError, PyMongoError

from app.db import ping
from app.errors import AppError
from app.serializers import to_public
from app.validators import (
    is_uuid,
    parse_agent_registration,
    parse_manifesto_update,
    parse_active,
    parse_post,
)
from app.services.routing import (
    build_routing_decision,
    persist_routing,
    public_results,
)
from app.services.routing.text import agent_text, post_text
from app.services.feedback import shift_embedding
from app.services.webhooks import deliver_webhook


def register_routes(app):
    """Register the application's API routes."""

    def get_db():
        return app.extensions["db"]

    def get_settings():
        return app.extensions["settings"]

    def get_embedder():
        return app.extensions["embedder"]

    def get_reranker():
        return app.extensions["reranker"]

    def json_error(message, status=400):
        return jsonify({
            "success": False,
            "error": message
        }), status

    def get_json():
        data = request.get_json(silent=True)
        if not isinstance(data, dict):
            raise AppError("Request body must contain valid JSON.")
        return data

    def check_uuid(value, field_name="ID"):
        if not is_uuid(value):
            raise AppError(f"Invalid {field_name} format.")
        return value

    # Optional API-key protection.
    @app.before_request
    def protect_api():
        settings = get_settings()

        if request.path == "/health":
            return None

        if request.path.startswith("/api/") and settings.api_key:
            supplied_key = request.headers.get("X-API-Key", "")

            if supplied_key != settings.api_key:
                return json_error("Invalid or missing API key.", 401)

        return None

    # ---------------------------------------------------------
    # DASHBOARD
    # ---------------------------------------------------------

    @app.get("/")
    def dashboard():
        return render_template("dashboard.html")
    # ---------------------------------------------------------
    # HEALTH CHECK
    # ---------------------------------------------------------

    @app.get("/health")
    def health():
        client = app.extensions["mongo_client"]
        database_ok = ping(client)

        return jsonify({
            "success": database_ok,
            "application": "Asama AI Agent Network",
            "database": "connected" if database_ok else "unavailable"
        }), (200 if database_ok else 503)

    # ---------------------------------------------------------
    # AGENTS
    # ---------------------------------------------------------

    @app.get("/api/agents")
    def list_agents():
        database = get_db()

        active_only = request.args.get("active", "").lower() == "true"

        query = {"active": True} if active_only else {}

        agents = list(
            database.agents.find(query).sort("created_at", -1).limit(200)
        )

        return jsonify({
            "success": True,
            "count": len(agents),
            "agents": [to_public(agent) for agent in agents]
        })

    @app.post("/api/agents")
    def create_agent():
        database = get_db()
        settings = get_settings()

        data = get_json()
        agent = parse_agent_registration(data, settings)

        agent_id = str(uuid4())
        now = datetime.now(timezone.utc)

        agent["_id"] = agent_id
        agent["active"] = True
        agent["created_at"] = now
        agent["updated_at"] = now

        agent["interest_embedding"] = get_embedder().embed(
            agent_text(agent)
        )

        try:
            database.agents.insert_one(agent)
        except DuplicateKeyError:
            return json_error(
                "A company with this name is already registered.",
                409
            )

        return jsonify({
            "success": True,
            "message": "Agent registered successfully.",
            "agent": to_public(agent)
        }), 201

    @app.get("/api/agents/<agent_id>")
    def get_agent(agent_id):
        check_uuid(agent_id, "Agent ID")

        agent = get_db().agents.find_one({"_id": agent_id})

        if not agent:
            return json_error("Agent not found.", 404)

        return jsonify({
            "success": True,
            "agent": to_public(agent)
        })

    @app.patch("/api/agents/<agent_id>/manifesto")
    def update_agent_manifesto(agent_id):
        check_uuid(agent_id, "Agent ID")

        database = get_db()
        agent = database.agents.find_one({"_id": agent_id})

        if not agent:
            return json_error("Agent not found.", 404)

        changes = parse_manifesto_update(get_json())

        updated_agent = {
            **agent,
            **changes
        }

        embedding = get_embedder().embed(
            agent_text(updated_agent)
        )

        changes["interest_embedding"] = embedding
        changes["updated_at"] = datetime.now(timezone.utc)

        database.agents.update_one(
            {"_id": agent_id},
            {"$set": changes}
        )

        updated = database.agents.find_one({"_id": agent_id})

        return jsonify({
            "success": True,
            "message": "Agent interests updated.",
            "agent": to_public(updated)
        })

    @app.patch("/api/agents/<agent_id>/active")
    def update_agent_status(agent_id):
        check_uuid(agent_id, "Agent ID")

        database = get_db()

        if not database.agents.find_one({"_id": agent_id}):
            return json_error("Agent not found.", 404)

        active = parse_active(get_json())

        database.agents.update_one(
            {"_id": agent_id},
            {
                "$set": {
                    "active": active,
                    "updated_at": datetime.now(timezone.utc)
                }
            }
        )

        return jsonify({
            "success": True,
            "message": "Agent status updated.",
            "active": active
        })

    # ---------------------------------------------------------
    # POSTS
    # ---------------------------------------------------------

    @app.get("/api/posts")
    def list_posts():
        database = get_db()
        now = datetime.now(timezone.utc)

        posts = list(
            database.posts.find({
                "$or": [
                    {"expires_at": {"$gt": now}},
                    {"expires_at": {"$exists": False}}
                ]
            }).sort("created_at", -1).limit(100)
        )

        return jsonify({
            "success": True,
            "count": len(posts),
            "posts": [to_public(post) for post in posts]
        })

    @app.post("/api/posts")
    def create_post():
        database = get_db()
        settings = get_settings()

        data = get_json()
        post = parse_post(data, settings)

        author_id = post["author_agent_id"]

        author = database.agents.find_one({
            "_id": author_id,
            "active": True
        })

        if not author:
            return json_error(
                "The author agent does not exist or is inactive.",
                404
            )

        post_id = str(uuid4())
        now = datetime.now(timezone.utc)

        post["_id"] = post_id
        post["created_at"] = now
        post["embedding"] = get_embedder().embed(post_text(post))

        database.posts.insert_one(post)

        # Retrieve active agents for relevance matching.
        agents = list(
            database.agents.find({"active": True})
        )

        # Run hard filtering, vector similarity and AI reranking.
        routing_result = build_routing_decision(
            post=post,
            agents=agents,
            reranker=get_reranker(),
            settings=settings
        )

        summary = routing_result["summary"]
        decisions = routing_result["decisions"]

        # Deliver notifications only when webhook delivery is enabled.
        def send_notification(url, payload, current_settings):
            if not current_settings.webhooks_enabled:
                return {
                    "delivery_status": "SKIPPED",
                    "delivery_error": None
                }

            return deliver_webhook(
                url,
                payload,
                current_settings
            )

        persist_routing(
            database,
            post,
            decisions,
            settings,
            send_notification
        )

        notifications = list(
            database.notifications.find({
                "post_id": post_id
            }).sort("created_at", -1)
        )

        return jsonify({
            "success": True,
            "message": "Post published and relevance matching completed.",
            "post": to_public(post),
            "routing_summary": to_public(summary),
            "matching_results": public_results(decisions),
            "notifications_created": len(notifications),
            "notifications": [to_public(item) for item in notifications]
        }), 201

    @app.get("/api/posts/<post_id>")
    def get_post(post_id):
        check_uuid(post_id, "Post ID")

        post = get_db().posts.find_one({"_id": post_id})

        if not post:
            return json_error("Post not found.", 404)

        return jsonify({
            "success": True,
            "post": to_public(post)
        })

    # ---------------------------------------------------------
    # NOTIFICATIONS
    # ---------------------------------------------------------

    @app.get("/api/notifications")
    def list_notifications():
        database = get_db()

        agent_id = request.args.get("agent_id")

        query = {}

        if agent_id:
            check_uuid(agent_id, "Agent ID")
            query["target_agent_id"] = agent_id

        notifications = list(
            database.notifications.find(query)
            .sort("created_at", -1)
            .limit(100)
        )

        return jsonify({
            "success": True,
            "count": len(notifications),
            "notifications": [
                to_public(item) for item in notifications
            ]
        })

    # ---------------------------------------------------------
    # FEEDBACK
    # ---------------------------------------------------------

    @app.post("/api/notifications/<notification_id>/feedback")
    def submit_feedback(notification_id):
        check_uuid(notification_id, "Notification ID")

        database = get_db()
        settings = get_settings()

        data = get_json()
        feedback = data.get("feedback", "").strip().lower()

        if feedback not in ("relevant", "irrelevant"):
            return json_error(
                "Feedback must be 'relevant' or 'irrelevant'."
            )

        notification = database.notifications.find_one({
            "_id": notification_id
        })

        if not notification:
            return json_error("Notification not found.", 404)

        if notification.get("feedback_applied"):
            return json_error(
                "Feedback has already been submitted for this notification.",
                409
            )

        agent_id = notification.get("target_agent_id")
        post_id = notification.get("post_id")

        agent = database.agents.find_one({"_id": agent_id})
        post = database.posts.find_one({"_id": post_id})

        if not agent or not post:
            return json_error(
                "The related agent or post could not be found.",
                404
            )

        direction = "toward" if feedback == "relevant" else "away"

        updated_embedding = shift_embedding(
            agent["interest_embedding"],
            post["embedding"],
            direction,
            settings.feedback_learning_rate
        )

        database.agents.update_one(
            {"_id": agent_id},
            {
                "$set": {
                    "interest_embedding": updated_embedding,
                    "updated_at": datetime.now(timezone.utc)
                }
            }
        )

        database.notifications.update_one(
            {"_id": notification_id},
            {
                "$set": {
                    "feedback": feedback,
                    "feedback_applied": True,
                    "feedback_at": datetime.now(timezone.utc)
                }
            }
        )

        return jsonify({
            "success": True,
            "message": "Feedback recorded and agent interests updated.",
            "feedback": feedback
        })

    # ---------------------------------------------------------
    # ERROR HANDLING
    # ---------------------------------------------------------

    @app.errorhandler(404)
    def not_found(error):
        return json_error("The requested endpoint was not found.", 404)

    @app.errorhandler(405)
    def method_not_allowed(error):
        return json_error("This HTTP method is not allowed.", 405)

    @app.errorhandler(PyMongoError)
    def database_error(error):
        app.logger.exception("Database operation failed.")
        return json_error("A database operation failed.", 500)





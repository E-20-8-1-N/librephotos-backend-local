"""The path-based integration API's request and response."""

from rest_framework import serializers


class BackendPathRequest(serializers.Serializer[None]):
    path = serializers.CharField()


class BackendSetCaptionRequest(serializers.Serializer[None]):
    """Cetapod's caption and Things for the photo or video at ``path``."""

    path = serializers.CharField()
    caption = serializers.CharField(allow_blank=True)
    things = serializers.ListField(
        child=serializers.CharField(allow_blank=True), allow_empty=True
    )


class BackendJobResponse(serializers.Serializer[None]):
    status = serializers.BooleanField()
    job_id = serializers.UUIDField()
    username = serializers.CharField()
    path = serializers.CharField()
    scan_directory = serializers.CharField(required=False)

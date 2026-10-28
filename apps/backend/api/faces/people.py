from collections.abc import Collection

from django.db import transaction
from django.db.models import Prefetch, Q, QuerySet

from api.faces.labels import recreate_search_captions
from api.models.face import Face
from api.models.person import Person, PersonQuerySet
from api.models.photo import Photo
from api.models.user import User


def referencing(person_ids: Collection[int]) -> Q:
    return (
        Q(person__in=person_ids)
        | Q(cluster_person__in=person_ids)
        | Q(classification_person__in=person_ids)
    )


def lock_faces(faces: Q) -> None:
    list(
        Face.objects.filter(faces)
        .order_by("pk")
        .select_for_update(no_key=True)
        .values_list("pk", flat=True)
    )


def lock_faces_of(person_ids: Collection[int]) -> None:
    lock_faces(referencing(person_ids))


def delete_people(people: PersonQuerySet) -> None:
    with transaction.atomic():
        locked = people.lock_for_delete()
        lock_faces_of(locked)
        Person.objects.filter(pk__in=locked).delete()


def refresh_person_search(person: Person, user: User) -> None:
    _refresh_search_captions(
        Photo.objects.owned_by(user).filter(faces__person=person).distinct()
    )


def delete_person(person: Person, user: User) -> None:
    """Delete a person and remove their face labels from photo search."""
    with transaction.atomic():
        # SET_NULL unlinks the faces on deletion, so remember the photos first.
        photo_ids = list(
            Photo.objects.owned_by(user)
            .filter(faces__person=person)
            .values_list("pk", flat=True)
            .distinct()
        )
        delete_people(Person.objects.filter(pk=person.pk))
        # Load faces after the delete so their cached people are up to date.
        _refresh_search_captions(Photo.objects.owned_by(user).filter(pk__in=photo_ids))


def _refresh_search_captions(photos: QuerySet[Photo]) -> None:
    """Load every caption source in bulk before rebuilding the search rows."""
    recreate_search_captions(
        list(
            photos.select_related(
                "main_file", "metadata", "caption_instance"
            ).prefetch_related(
                "files",
                Prefetch("faces", queryset=Face.objects.select_related("person")),
            )
        )
    )

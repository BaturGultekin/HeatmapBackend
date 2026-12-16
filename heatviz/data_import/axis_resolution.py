"""Resolve biological feature and sample matrix orientation."""


def resolve_feature_axis(
    metadata=None,
    cluster_axis_choice="auto",
    homepage=False,
):
    """Resolve the biological feature axis without guessing.

    Explicit user choices take priority.
    Homepage datasets retain their original row-feature convention.
    Automatic resolution is allowed only when metadata exists
    exclusively on one physical matrix axis.
    """

    if cluster_axis_choice in ("row", "col"):
        feature_axis = cluster_axis_choice
        method = "user_override"
        requires_confirmation = False

    elif homepage:
        feature_axis = "row"
        method = "homepage_default"
        requires_confirmation = False

    else:
        metadata = metadata if isinstance(metadata, dict) else {}

        row_fields = metadata.get("row") or {}
        col_fields = metadata.get("col") or {}

        has_row_metadata = (
            isinstance(row_fields, dict) and bool(row_fields)
        )

        has_col_metadata = (
            isinstance(col_fields, dict) and bool(col_fields)
        )

        if has_col_metadata and not has_row_metadata:
            feature_axis = "row"
            method = "metadata_opposite_axis"
            requires_confirmation = False

        elif has_row_metadata and not has_col_metadata:
            feature_axis = "col"
            method = "metadata_opposite_axis"
            requires_confirmation = False

        else:
            feature_axis = None
            method = "ambiguous_metadata"
            requires_confirmation = True

    sample_axis = (
        "col" if feature_axis == "row"
        else "row" if feature_axis == "col"
        else None
    )

    return {
        "feature_axis": feature_axis,
        "sample_axis": sample_axis,
        "method": method,
        "requires_confirmation": requires_confirmation,
    }

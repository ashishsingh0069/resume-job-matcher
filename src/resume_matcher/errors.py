"""
errors.py
---------
Typed exceptions for the resume-matcher pipeline.

All errors are plain subclasses of Exception so they can be caught
individually or together as Exception in the Streamlit UI.
"""


class ParsingError(Exception):
    """Raised when a resume file cannot be read or yields no usable text.

    The message is user-facing: it should be a plain sentence with a next step.
    Example:
        raise ParsingError(
            "No readable text was found. The file may be a scanned image, "
            "which is not supported. Try a text-based PDF or paste your resume text."
        )
    """


class EmptyInputError(Exception):
    """Raised when the resume or job-description text is empty or too short
    to process after cleaning.

    Example:
        raise EmptyInputError("Please paste the job description.")
    """


class NoRequirementsError(Exception):
    """Raised when the job-description parser finds no extractable requirements.

    Example:
        raise NoRequirementsError(
            "We could not find any requirements in this job description. "
            "Please paste the full posting."
        )
    """

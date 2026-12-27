
from pydantic import BaseModel, Field, ConfigDict


# ==================================================
# 1. SOURCE EVIDENCE
# ==================================================

class SourceEvidence(BaseModel):

    model_config = ConfigDict(extra="forbid")

    source_url: str

    quote: str = Field(min_length=12)


class AudienceEvidence(BaseModel):

    model_config = ConfigDict(extra="forbid")

    audience: str

    source_url: str

    quote: str = Field(min_length=12)


# ==================================================
# 2. LLM LEADERSHIP EXTRACTION
# ==================================================

class LeadershipCandidate(BaseModel):

    model_config = ConfigDict(extra="forbid")

    name: str

    role: str

    source_url: str

    evidence_quote: str = Field(min_length=12)


# ==================================================
# 3. LLM EXTRACTION RESPONSE
# ==================================================

class LLMCompanyExtraction(BaseModel):

    model_config = ConfigDict(extra="forbid")

    company_name: str

    company_overview: str

    overview_evidence: list[SourceEvidence] = Field(
        default_factory=list
    )

    target_audience_evidence: list[AudienceEvidence] = Field(
        default_factory=list
    )

    # Leadership may be unavailable on a website.
    leadership: list[LeadershipCandidate] = Field(
        default_factory=list
    )


# ==================================================
# 4. VERIFIED LEADERSHIP
# ==================================================

class LeadershipMember(BaseModel):

    model_config = ConfigDict(extra="forbid")

    name: str

    role: str

    linkedin_url: str | None = None

    source_url: str

    evidence_quote: str


# ==================================================
# 5. VERIFIED EMAIL EVIDENCE
# ==================================================

class ContactEmailEvidence(BaseModel):

    model_config = ConfigDict(extra="forbid")

    email: str

    source_url: str

    quote: str


# ==================================================
# 6. FINAL COMPANY INTELLIGENCE
# ==================================================

class CompanyIntelligence(BaseModel):

    model_config = ConfigDict(extra="forbid")

    company_name: str

    company_overview: str

    overview_evidence: list[SourceEvidence] = Field(
        default_factory=list
    )

    target_audience: list[str] = Field(
        default_factory=list
    )

    target_audience_evidence: list[AudienceEvidence] = Field(
        default_factory=list
    )

    contact_emails: list[str] = Field(
        default_factory=list
    )

    contact_email_evidence: list[ContactEmailEvidence] = Field(
        default_factory=list
    )

    leadership: list[LeadershipMember] = Field(
        default_factory=list
    )

    confidence_score: float = Field(
        ge=0.0,
        le=1.0
    )

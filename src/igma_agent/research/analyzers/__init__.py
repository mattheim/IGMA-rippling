"""Analyzer functions that convert collected source data into structured findings."""

from igma_agent.research.analyzers.base import AnalyzerRegistry
from igma_agent.research.analyzers.ads_analysis import (
    AdsAnalysisResultModel,
    AdsClaimModel,
    analyze_ads_documents,
    analyze_ads_source,
    build_ads_claim_extraction_prompt,
)
from igma_agent.research.analyzers.press_analysis import (
    PressAnalysisResultModel,
    PressClaimModel,
    analyze_press_documents,
    analyze_press_source,
    build_press_claim_extraction_prompt,
)
from igma_agent.research.analyzers.social_analysis import (
    SocialAnalysisResultModel,
    SocialClaimModel,
    analyze_social_documents,
    analyze_social_source,
    build_social_claim_extraction_prompt,
)
from igma_agent.research.analyzers.web_analysis import (
    ClaimModel,
    WebsiteAnalysisResultModel,
    analyze_website_source,
    analyze_website_documents,
    build_website_claim_extraction_prompt,
)

__all__ = [
    "AnalyzerRegistry",
    "AdsAnalysisResultModel",
    "AdsClaimModel",
    "analyze_ads_documents",
    "analyze_ads_source",
    "build_ads_claim_extraction_prompt",
    "PressAnalysisResultModel",
    "PressClaimModel",
    "analyze_press_documents",
    "analyze_press_source",
    "build_press_claim_extraction_prompt",
    "SocialAnalysisResultModel",
    "SocialClaimModel",
    "analyze_social_documents",
    "analyze_social_source",
    "build_social_claim_extraction_prompt",
    "ClaimModel",
    "WebsiteAnalysisResultModel",
    "analyze_website_source",
    "analyze_website_documents",
    "build_website_claim_extraction_prompt",
]

/**
 * Vector-Based Matching Algorithm for Smart Job Link
 * 
 * This module implements a hybrid approach:
 * 1. GPT extraction of 5 dimensions from job/candidate text
 * 2. Sentence-BERT embeddings for each dimension
 * 3. Cosine similarity scoring with weighted averages
 * 4. Deterministic, fast matching with semantic understanding
 */

import OpenAI from "openai";
import { storeEmbeddings, retrieveEmbeddings, hasEmbeddings } from './embeddingStorage';
import { anonymizeResumeText } from './dataAnonymization';

// Initialize OpenAI client for extraction phase
const openai = new OpenAI({
  apiKey: process.env.OPENAI_API_KEY,
});

// Dimension weights (same as original algorithm)
const DIMENSION_WEIGHTS = {
  hardSkills: 0.35,    // 35% of total score
  softSkills: 0.20,    // 20% of total score
  industryFit: 0.20,   // 20% of total score (renamed from industryExperience)
  roleExperience: 0.20, // 20% of total score
  culturalFit: 0.05     // 5% of total score
};

// Interface for extracted dimensions
export interface ExtractedDimensions {
  hardSkills: string;
  softSkills: string;
  industryFit: string;
  roleExperience: string;
  culturalFit: string;
}

// Interface for dimension embeddings
export interface DimensionEmbeddings {
  hardSkills: number[];
  softSkills: number[];
  industryFit: number[];
  roleExperience: number[];
  culturalFit: number[];
}

// Interface for dimension scores
interface DimensionScores {
  hardSkills: number;
  softSkills: number;
  industryFit: number;
  roleExperience: number;
  culturalFit: number;
  overallScore: number;
}

// Interface for match result
interface VectorMatchResult {
  matchScore: string;
  dimensionScores: DimensionScores;
  matchDetails: string;
  topMatches: string[];
  improvementAreas: string[];
}

/**
 * Phase 1: Extract dimensions from text using GPT
 */
export async function extractDimensionsFromText(
  text: string,
  textType: 'job' | 'candidate'
): Promise<ExtractedDimensions> {
  try {
    // Anonymize candidate data before sending to OpenAI for GDPR compliance
    const processedText = textType === 'candidate' ? anonymizeResumeText(text) : text;
    
    const prompt = textType === 'job' 
      ? createJobExtractionPrompt(processedText)
      : createCandidateExtractionPrompt(processedText);

    const response = await openai.chat.completions.create({
      model: "gpt-4o",
      messages: [{ role: "user", content: prompt }],
      response_format: { type: "json_object" },
      temperature: 0.1, // Very low temperature for consistent extraction
    });

    const result = JSON.parse(response.choices[0].message.content || "{}");
    
    return {
      hardSkills: result.hardSkills || "",
      softSkills: result.softSkills || "",
      industryFit: result.industryFit || "",
      roleExperience: result.roleExperience || "",
      culturalFit: result.culturalFit || ""
    };
  } catch (error) {
    console.error("Error extracting dimensions:", error);
    // Return empty dimensions on error
    return {
      hardSkills: "",
      softSkills: "",
      industryFit: "",
      roleExperience: "",
      culturalFit: ""
    };
  }
}

/**
 * Create extraction prompt for job descriptions
 */
function createJobExtractionPrompt(jobText: string): string {
  return `
Extract the following 5 dimensions from this job description. Format each as a semicolon-separated list of key terms or brief phrases.

Job Description:
${jobText}

Extract these dimensions:

1. hardSkills: Technical skills, programming languages, tools, certifications, domain expertise required
2. softSkills: Interpersonal skills, communication, leadership, problem-solving, teamwork abilities mentioned
3. industryFit: Industry sectors, business domains, company types, market focus areas
4. roleExperience: Job title level, years of experience, specific responsibilities, management requirements
5. culturalFit: Company values, work style preferences, team dynamics, work environment mentions

Return as JSON:
{
  "hardSkills": "skill1; skill2; skill3",
  "softSkills": "soft1; soft2; soft3", 
  "industryFit": "industry1; industry2; industry3",
  "roleExperience": "level; years; responsibility1; responsibility2",
  "culturalFit": "value1; value2; workstyle1; workstyle2"
}
`;
}

/**
 * Create extraction prompt for candidate profiles
 */
function createCandidateExtractionPrompt(candidateText: string): string {
  return `
Extract the following 5 dimensions from this candidate profile. Format each as a semicolon-separated list of key terms or brief phrases.

Candidate Profile:
${candidateText}

Extract these dimensions:

1. hardSkills: Technical skills, programming languages, tools, certifications, domain expertise demonstrated
2. softSkills: Leadership experience, communication abilities, problem-solving examples, teamwork mentions
3. industryFit: Industries worked in, business domains, company types, market experience
4. roleExperience: Job titles held, years of experience, specific achievements, management experience
5. culturalFit: Work preferences, values demonstrated, team collaboration style, work environment fit

Return as JSON:
{
  "hardSkills": "skill1; skill2; skill3",
  "softSkills": "soft1; soft2; soft3",
  "industryFit": "industry1; industry2; industry3", 
  "roleExperience": "level; years; achievement1; achievement2",
  "culturalFit": "preference1; preference2; workstyle1; workstyle2"
}
`;
}

/**
 * Phase 2: Generate embeddings using OpenAI text-embedding-3-small
 * Provides high-quality semantic vector representations for each dimension
 */
export async function generateEmbeddings(dimensions: ExtractedDimensions): Promise<DimensionEmbeddings> {
  const openai = new OpenAI({ apiKey: process.env.OPENAI_API_KEY });
  
  try {
    // Generate embeddings for all dimensions in parallel
    const [hardSkillsEmb, softSkillsEmb, industryFitEmb, roleExperienceEmb, culturalFitEmb] = 
      await Promise.all([
        getTextEmbedding(openai, dimensions.hardSkills),
        getTextEmbedding(openai, dimensions.softSkills),
        getTextEmbedding(openai, dimensions.industryFit),
        getTextEmbedding(openai, dimensions.roleExperience),
        getTextEmbedding(openai, dimensions.culturalFit)
      ]);
    
    return {
      hardSkills: hardSkillsEmb,
      softSkills: softSkillsEmb,
      industryFit: industryFitEmb,
      roleExperience: roleExperienceEmb,
      culturalFit: culturalFitEmb
    };
  } catch (error) {
    console.error("Error generating OpenAI embeddings:", error);
    // Fallback to simulated embeddings if OpenAI fails
    return {
      hardSkills: textToVector(dimensions.hardSkills),
      softSkills: textToVector(dimensions.softSkills),
      industryFit: textToVector(dimensions.industryFit),
      roleExperience: textToVector(dimensions.roleExperience),
      culturalFit: textToVector(dimensions.culturalFit)
    };
  }
}

/**
 * Get OpenAI text embedding for a single text input
 */
async function getTextEmbedding(openai: OpenAI, text: string): Promise<number[]> {
  if (!text || text.trim().length === 0) {
    // Return zero vector for empty text
    return new Array(1536).fill(0); // text-embedding-3-small has 1536 dimensions
  }
  
  const response = await openai.embeddings.create({
    model: "text-embedding-3-small",
    input: text.trim(),
    encoding_format: "float"
  });
  
  return response.data[0].embedding;
}

/**
 * Fallback text to vector conversion for when OpenAI embeddings fail
 * Creates simple hash-based vectors as backup
 */
function textToVector(text: string): number[] {
  if (!text.trim()) return new Array(1536).fill(0); // Match OpenAI embedding dimensions
  
  const normalizedText = text.toLowerCase().trim();
  const vector = new Array(1536).fill(0);
  const hash = simpleHash(normalizedText);
  
  // Create a simple deterministic vector based on text hash
  for (let i = 0; i < 1536; i++) {
    vector[i] = Math.sin(hash * (i + 1) * 0.001) * 0.5;
  }
  
  // Normalize vector to unit length
  const magnitude = Math.sqrt(vector.reduce((sum, val) => sum + val * val, 0));
  return magnitude > 0 ? vector.map(val => val / magnitude) : vector;
}

/**
 * Simple hash function for deterministic vector generation
 */
function simpleHash(str: string): number {
  let hash = 0;
  for (let i = 0; i < str.length; i++) {
    const char = str.charCodeAt(i);
    hash = ((hash << 5) - hash) + char;
    hash = hash & hash; // Convert to 32-bit integer
  }
  return Math.abs(hash);
}

/**
 * Phase 3: Compute cosine similarity between two vectors
 */
function cosineSimilarity(vectorA: number[], vectorB: number[]): number {
  if (vectorA.length !== vectorB.length) return 0;
  if (vectorA.length === 0) return 0;
  
  let dotProduct = 0;
  let magnitudeA = 0;
  let magnitudeB = 0;
  
  for (let i = 0; i < vectorA.length; i++) {
    dotProduct += vectorA[i] * vectorB[i];
    magnitudeA += vectorA[i] * vectorA[i];
    magnitudeB += vectorB[i] * vectorB[i];
  }
  
  magnitudeA = Math.sqrt(magnitudeA);
  magnitudeB = Math.sqrt(magnitudeB);
  
  if (magnitudeA === 0 || magnitudeB === 0) return 0;
  
  return dotProduct / (magnitudeA * magnitudeB);
}

/**
 * Main vector matching function with caching support
 */
export async function analyzeWithVectorSimilarity(
  jobText: string,
  candidateText: string,
  jobId?: number,
  candidateId?: number
): Promise<VectorMatchResult> {
  try {
    let jobDimensions: ExtractedDimensions;
    let jobEmbeddings: DimensionEmbeddings;
    let candidateDimensions: ExtractedDimensions;
    let candidateEmbeddings: DimensionEmbeddings;
    
    // Phase 1: Try to retrieve cached job embeddings
    if (jobId) {
      const cachedJob = await retrieveEmbeddings('job', jobId);
      if (cachedJob) {
        console.log("Using cached job embeddings");
        jobDimensions = cachedJob.dimensions;
        jobEmbeddings = cachedJob.embeddings;
      } else {
        console.log("Extracting dimensions and generating embeddings for job...");
        jobDimensions = await extractDimensionsFromText(jobText, 'job');
        jobEmbeddings = await generateEmbeddings(jobDimensions);
        await storeEmbeddings('job', jobId, jobEmbeddings, jobDimensions);
      }
    } else {
      console.log("Extracting dimensions and generating embeddings for job (no caching)...");
      jobDimensions = await extractDimensionsFromText(jobText, 'job');
      jobEmbeddings = await generateEmbeddings(jobDimensions);
    }
    
    // Phase 2: Try to retrieve cached candidate embeddings
    if (candidateId) {
      const cachedCandidate = await retrieveEmbeddings('candidate', candidateId);
      if (cachedCandidate) {
        console.log("Using cached candidate embeddings");
        candidateDimensions = cachedCandidate.dimensions;
        candidateEmbeddings = cachedCandidate.embeddings;
      } else {
        console.log("Extracting dimensions and generating embeddings for candidate...");
        candidateDimensions = await extractDimensionsFromText(candidateText, 'candidate');
        candidateEmbeddings = await generateEmbeddings(candidateDimensions);
        await storeEmbeddings('candidate', candidateId, candidateEmbeddings, candidateDimensions);
      }
    } else {
      console.log("Extracting dimensions and generating embeddings for candidate (no caching)...");
      candidateDimensions = await extractDimensionsFromText(candidateText, 'candidate');
      candidateEmbeddings = await generateEmbeddings(candidateDimensions);
    }
    
    // Phase 3: Compute similarity scores and normalize to 0-100 scale
    console.log("Computing similarity scores...");
    
    // Helper function to normalize cosine similarity (-1 to 1) to percentage (0 to 100)
    const normalizeScore = (similarity: number): number => {
      // Handle edge cases
      if (isNaN(similarity) || !isFinite(similarity)) {
        console.log("Warning: Invalid similarity value:", similarity, "- defaulting to 50%");
        return 50; // Default to neutral score
      }
      
      // Convert from [-1, 1] to [0, 100] and ensure bounds
      const normalized = Math.max(0, Math.min(100, (similarity + 1) * 50));
      console.log(`Similarity: ${similarity.toFixed(3)} -> Normalized: ${normalized.toFixed(1)}%`);
      return normalized;
    };
    
    const hardSkillsScore = normalizeScore(cosineSimilarity(
      jobEmbeddings.hardSkills, 
      candidateEmbeddings.hardSkills
    ));
    
    const softSkillsScore = normalizeScore(cosineSimilarity(
      jobEmbeddings.softSkills, 
      candidateEmbeddings.softSkills
    ));
    
    const industryFitScore = normalizeScore(cosineSimilarity(
      jobEmbeddings.industryFit, 
      candidateEmbeddings.industryFit
    ));
    
    const roleExperienceScore = normalizeScore(cosineSimilarity(
      jobEmbeddings.roleExperience, 
      candidateEmbeddings.roleExperience
    ));
    
    const culturalFitScore = normalizeScore(cosineSimilarity(
      jobEmbeddings.culturalFit, 
      candidateEmbeddings.culturalFit
    ));
    
    // Calculate weighted overall score
    const overallScore = (
      hardSkillsScore * DIMENSION_WEIGHTS.hardSkills +
      softSkillsScore * DIMENSION_WEIGHTS.softSkills +
      industryFitScore * DIMENSION_WEIGHTS.industryFit +
      roleExperienceScore * DIMENSION_WEIGHTS.roleExperience +
      culturalFitScore * DIMENSION_WEIGHTS.culturalFit
    );
    
    // Ensure all scores are within valid bounds (0-100)
    const ensureBounds = (score: number): number => Math.max(0, Math.min(100, Math.round(score)));
    
    const dimensionScores: DimensionScores = {
      hardSkills: ensureBounds(hardSkillsScore),
      softSkills: ensureBounds(softSkillsScore),
      industryFit: ensureBounds(industryFitScore),
      roleExperience: ensureBounds(roleExperienceScore),
      culturalFit: ensureBounds(culturalFitScore),
      overallScore: ensureBounds(overallScore)
    };
    
    console.log("Final dimension scores:", dimensionScores);
    
    // Generate insights based on scores and extracted dimensions
    const { topMatches, improvementAreas } = generateMatchInsights(
      dimensionScores,
      jobDimensions,
      candidateDimensions
    );
    
    return {
      matchScore: dimensionScores.overallScore.toString(),
      dimensionScores,
      matchDetails: "Generated via cosine similarity over semantically extracted vectors.",
      topMatches,
      improvementAreas
    };
    
  } catch (error) {
    console.error("Error in vector similarity analysis:", error);
    
    // Return default scores on error
    return {
      matchScore: "0",
      dimensionScores: {
        hardSkills: 0,
        softSkills: 0,
        industryFit: 0,
        roleExperience: 0,
        culturalFit: 0,
        overallScore: 0
      },
      matchDetails: "Error in vector similarity computation.",
      topMatches: [],
      improvementAreas: ["Unable to analyze match at this time"]
    };
  }
}

/**
 * Generate insights based on dimension scores and extracted text
 */
function generateMatchInsights(
  scores: DimensionScores,
  jobDimensions: ExtractedDimensions,
  candidateDimensions: ExtractedDimensions
): { topMatches: string[]; improvementAreas: string[] } {
  const topMatches: string[] = [];
  const improvementAreas: string[] = [];
  
  // Identify top matches (scores > 75)
  if (scores.hardSkills > 75) {
    topMatches.push("Strong technical skills alignment");
  }
  if (scores.softSkills > 75) {
    topMatches.push("Excellent soft skills match");
  }
  if (scores.industryFit > 75) {
    topMatches.push("Relevant industry background");
  }
  if (scores.roleExperience > 75) {
    topMatches.push("Appropriate experience level");
  }
  if (scores.culturalFit > 75) {
    topMatches.push("Good cultural alignment");
  }
  
  // Identify improvement areas (scores < 60)
  if (scores.hardSkills < 60) {
    improvementAreas.push("Technical skills gap needs addressing");
  }
  if (scores.softSkills < 60) {
    improvementAreas.push("Soft skills development opportunity");
  }
  if (scores.industryFit < 60) {
    improvementAreas.push("Limited industry experience");
  }
  if (scores.roleExperience < 60) {
    improvementAreas.push("Experience level mismatch");
  }
  if (scores.culturalFit < 60) {
    improvementAreas.push("Cultural fit concerns");
  }
  
  // Ensure we have at least some insights
  if (topMatches.length === 0) {
    topMatches.push("Candidate shows potential for the role");
  }
  if (improvementAreas.length === 0) {
    improvementAreas.push("Consider specific role requirements alignment");
  }
  
  return { topMatches, improvementAreas };
}
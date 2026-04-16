"use client"

import { useState } from "react"
import { Shield, ExternalLink } from "lucide-react"
import { Button } from "@/components/ui/button"
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card"
import { Textarea } from "@/components/ui/textarea"
import { Progress } from "@/components/ui/progress"
import { Spinner } from "@/components/ui/spinner"
import { HowItWorks } from "@/components/how-it-works"
import { StatsSection } from "@/components/stats-section"
import { ExampleCards } from "@/components/example-cards"
import { NewsAnalyzer } from "@/components/news-analyzer"

export default function Home() {
  const [inputText, setInputText] = useState("")

  const handleSelectExample = (text: string) => {
    setInputText(text)
    document.getElementById("analyzer")?.scrollIntoView({ behavior: "smooth" })
  }

  return (
    <div className="min-h-screen flex flex-col">
      {/* Header */}
      <header className="border-b border-border/50">
        <div className="max-w-5xl mx-auto px-4 h-16 flex items-center justify-between">
          <div className="flex items-center gap-2">
            <Shield className="size-6 text-primary" />
            <span className="font-bold text-lg">VerifyAI</span>
          </div>
          <nav className="flex items-center gap-4">
            <Button variant="ghost" size="sm" asChild>
              <a href="#how-it-works">How It Works</a>
            </Button>
          </nav>
        </div>
      </header>

      {/* Hero Section */}
      <section className="py-16 md:py-24">
        <div className="max-w-3xl mx-auto px-4 text-center">
         
          <h1 className="text-4xl md:text-5xl font-bold tracking-tight mb-4 text-balance">
            Detect Fake News with{" "}
            <span className="text-primary">Machine Learning</span>
          </h1>
          <p className="text-lg text-muted-foreground mb-8 max-w-2xl mx-auto text-pretty">
            Our AI analyzes text patterns, linguistic cues, and structural indicators 
            to help you identify misinformation and verify content credibility.
          </p>
          <div className="flex items-center justify-center gap-4">
            <Button size="lg" asChild>
              <a href="#analyzer">Try It Now</a>
            </Button>
            <Button variant="outline" size="lg" asChild>
              <a href="#how-it-works">Learn More</a>
            </Button>
          </div>
        </div>
      </section>

      {/* Stats */}
      <StatsSection />

      {/* Main Analyzer Section */}
      <section id="analyzer" className="py-16">
        <div className="max-w-3xl mx-auto px-4">
          <div className="text-center mb-8">
            <h2 className="text-2xl font-bold mb-2">Analyze Content</h2>
            <p className="text-muted-foreground">
              Paste any text below to check for misinformation indicators
            </p>
          </div>
          <NewsAnalyzerWithInput 
            initialText={inputText} 
            onTextChange={setInputText}
          />
        </div>
      </section>

      {/* Examples Section */}
      <section className="py-16 bg-secondary/20 border-y border-border/50">
        <div className="max-w-4xl mx-auto px-4">
          <div className="text-center mb-8">
            <h2 className="text-2xl font-bold mb-2">Example Texts</h2>
            <p className="text-muted-foreground">
              Click an example to see how the analyzer works
            </p>
          </div>
          <ExampleCards onSelectExample={handleSelectExample} />
        </div>
      </section>

      {/* How It Works */}
      <div id="how-it-works">
        <HowItWorks />
      </div>

      {/* Footer */}
      <footer className="mt-auto border-t border-border/50 py-8">
        <div className="max-w-5xl mx-auto px-4">
          <div className="flex flex-col md:flex-row items-center justify-between gap-4">
            <div className="flex items-center gap-2">
              <Shield className="size-5 text-primary" />
              <span className="font-semibold">VerifyAI</span>
              <span className="text-muted-foreground text-sm">
                &mdash; AI-powered fake news detection
              </span>
            </div>
            <div className="flex items-center gap-6 text-sm text-muted-foreground">
              <a href="#" className="hover:text-foreground transition-colors">
                Privacy
              </a>
              <a href="#" className="hover:text-foreground transition-colors">
                Terms
              </a>
            </div>
          </div>
          <div className="mt-6 pt-6 border-t border-border/50 text-center text-sm text-muted-foreground">
            <p>
              This tool is for educational purposes. Always verify information through 
              multiple credible sources.
            </p>
          </div>
        </div>
      </footer>
    </div>
  )
}

function NewsAnalyzerWithInput({ 
  initialText, 
  onTextChange 
}: { 
  initialText: string
  onTextChange: (text: string) => void 
}) {
  return <NewsAnalyzerControlled initialText={initialText} onTextChange={onTextChange} />
}

import { useEffect } from "react"
import { FileText, Sparkles, BarChart3, AlertTriangle, CheckCircle, XCircle } from "lucide-react"

interface AnalysisResult {
  prediction: "real" | "fake"
  confidence: number
  indicators: {
    name: string
    score: number
    description: string
  }[]
  summary: string
}

function analyzeText(text: string): Promise<AnalysisResult> {
  return new Promise((resolve) => {
    setTimeout(() => {
      const hasExclamation = (text.match(/!/g) || []).length > 2
      const hasAllCaps = /[A-Z]{5,}/.test(text)
      const hasEmotionalWords = /shocking|unbelievable|breaking|urgent|exclusive/i.test(text)
      const hasClickbait = /you won't believe|what happens next|doctors hate/i.test(text)
      const wordCount = text.split(/\s+/).length
      const hasSource = /according to|reported by|study shows|research indicates/i.test(text)
      const hasNumbers = /\d+%|\d+ percent|\$\d+/i.test(text)
      
      let fakeScore = 0
      const indicators = []
      
      if (hasExclamation) {
        fakeScore += 15
        indicators.push({
          name: "Excessive Punctuation",
          score: 15,
          description: "Multiple exclamation marks detected"
        })
      }
      
      if (hasAllCaps) {
        fakeScore += 20
        indicators.push({
          name: "Capitalization",
          score: 20,
          description: "Extended ALL CAPS text found"
        })
      }
      
      if (hasEmotionalWords) {
        fakeScore += 25
        indicators.push({
          name: "Emotional Language",
          score: 25,
          description: "Sensationalized or emotional words detected"
        })
      }
      
      if (hasClickbait) {
        fakeScore += 30
        indicators.push({
          name: "Clickbait Patterns",
          score: 30,
          description: "Common clickbait phrases identified"
        })
      }
      
      if (!hasSource && wordCount > 20) {
        fakeScore += 10
        indicators.push({
          name: "Missing Sources",
          score: 10,
          description: "No credible sources cited"
        })
      } else if (hasSource) {
        indicators.push({
          name: "Source Citations",
          score: -10,
          description: "Article references sources or studies"
        })
        fakeScore -= 10
      }
      
      if (hasNumbers) {
        indicators.push({
          name: "Factual Data",
          score: -5,
          description: "Contains specific statistics or figures"
        })
        fakeScore -= 5
      }
      
      if (wordCount < 15) {
        fakeScore += 5
        indicators.push({
          name: "Short Content",
          score: 5,
          description: "Very short text with limited context"
        })
      }
      
      fakeScore = Math.max(0, Math.min(100, fakeScore))
      const isFake = fakeScore > 40
      const confidence = isFake ? Math.min(95, 50 + fakeScore) : Math.min(95, 100 - fakeScore)
      
      resolve({
        prediction: isFake ? "fake" : "real",
        confidence,
        indicators: indicators.sort((a, b) => Math.abs(b.score) - Math.abs(a.score)),
        summary: isFake 
          ? "This text exhibits multiple characteristics commonly associated with misinformation, including sensationalized language and lack of credible sources."
          : "This text appears to follow standard journalistic practices with appropriate language and structure."
      })
    }, 1500 + Math.random() * 1000)
  })
}

function NewsAnalyzerControlled({ 
  initialText, 
  onTextChange 
}: { 
  initialText: string
  onTextChange: (text: string) => void 
}) {
  const [text, setText] = useState(initialText)
  const [isAnalyzing, setIsAnalyzing] = useState(false)
  const [result, setResult] = useState<AnalysisResult | null>(null)

  useEffect(() => {
    if (initialText && initialText !== text) {
      setText(initialText)
    }
  }, [initialText])

  const handleTextChange = (newText: string) => {
    setText(newText)
    onTextChange(newText)
  }

  const handleAnalyze = async () => {
    if (!text.trim()) return
    
    setIsAnalyzing(true)
    setResult(null)
    
    try {
      const analysis = await analyzeText(text)
      setResult(analysis)
    } finally {
      setIsAnalyzing(false)
    }
  }

  const handleClear = () => {
    setText("")
    onTextChange("")
    setResult(null)
  }

  return (
    <div className="flex flex-col gap-8">
      {/* Input Section */}
      <Card className="border-border/50">
        <CardHeader>
          <CardTitle className="flex items-center gap-2 text-lg">
            <FileText className="size-5 text-primary" />
            Input Text
          </CardTitle>
          <CardDescription>
            Paste a news article, social media post, or any text you want to verify
          </CardDescription>
        </CardHeader>
        <CardContent className="flex flex-col gap-4">
          <Textarea
            placeholder="Enter the news article or text you want to analyze..."
            value={text}
            onChange={(e) => handleTextChange(e.target.value)}
            className="min-h-[180px] resize-none bg-secondary/50 border-border/50"
          />
          <div className="flex items-center justify-between">
            <span className="text-sm text-muted-foreground">
              {text.split(/\s+/).filter(Boolean).length} words
            </span>
            <div className="flex gap-3">
              <Button
                variant="outline"
                onClick={handleClear}
                disabled={!text && !result}
              >
                Clear
              </Button>
              <Button
                onClick={handleAnalyze}
                disabled={!text.trim() || isAnalyzing}
                className="min-w-[120px]"
              >
                {isAnalyzing ? (
                  <>
                    <Spinner className="size-4" />
                    Analyzing
                  </>
                ) : (
                  <>
                    <Sparkles className="size-4" />
                    Analyze
                  </>
                )}
              </Button>
            </div>
          </div>
        </CardContent>
      </Card>

      {/* Results Section */}
      {(isAnalyzing || result) && (
        <Card className="border-border/50">
          <CardHeader>
            <CardTitle className="flex items-center gap-2 text-lg">
              <BarChart3 className="size-5 text-primary" />
              Analysis Results
            </CardTitle>
          </CardHeader>
          <CardContent>
            {isAnalyzing ? (
              <div className="flex flex-col items-center justify-center py-12 gap-4">
                <div className="relative">
                  <div className="size-16 rounded-full border-4 border-primary/20" />
                  <div className="absolute inset-0 size-16 rounded-full border-4 border-primary border-t-transparent animate-spin" />
                </div>
                <p className="text-muted-foreground">Analyzing text patterns...</p>
              </div>
            ) : result ? (
              <div className="flex flex-col gap-6">
                {/* Main Result */}
                <div className={`flex flex-col md:flex-row items-start md:items-center gap-4 p-6 rounded-lg ${
                  result.prediction === "fake" 
                    ? "bg-destructive/10 border border-destructive/20" 
                    : "bg-[oklch(0.75_0.18_145/0.1)] border border-[oklch(0.75_0.18_145/0.2)]"
                }`}>
                  {result.prediction === "fake" ? (
                    <XCircle className="size-12 text-destructive shrink-0" />
                  ) : (
                    <CheckCircle className="size-12 text-[oklch(0.75_0.18_145)] shrink-0" />
                  )}
                  <div className="flex-1">
                    <h3 className={`text-2xl font-bold ${
                      result.prediction === "fake" ? "text-destructive" : "text-[oklch(0.75_0.18_145)]"
                    }`}>
                      {result.prediction === "fake" ? "Likely Fake News" : "Likely Credible"}
                    </h3>
                    <p className="text-muted-foreground mt-1">{result.summary}</p>
                  </div>
                  <div className="text-left md:text-right shrink-0">
                    <div className={`text-3xl font-bold ${
                      result.prediction === "fake" ? "text-destructive" : "text-[oklch(0.75_0.18_145)]"
                    }`}>
                      {result.confidence}%
                    </div>
                    <p className="text-sm text-muted-foreground">Confidence</p>
                  </div>
                </div>

                {/* Confidence Bar */}
                <div className="flex flex-col gap-2">
                  <div className="flex justify-between text-sm">
                    <span className="text-muted-foreground">Credibility Score</span>
                    <span className="font-medium">
                      {result.prediction === "real" ? result.confidence : 100 - result.confidence}%
                    </span>
                  </div>
                  <div className="h-3 rounded-full bg-secondary overflow-hidden">
                    <div 
                      className="h-full rounded-full transition-all duration-500 bg-gradient-to-r from-destructive via-[oklch(0.8_0.15_85)] to-[oklch(0.75_0.18_145)]"
                      style={{ 
                        width: `${result.prediction === "real" ? result.confidence : 100 - result.confidence}%` 
                      }}
                    />
                  </div>
                  <div className="flex justify-between text-xs text-muted-foreground">
                    <span>Suspicious</span>
                    <span>Credible</span>
                  </div>
                </div>

                {/* Indicators */}
                {result.indicators.length > 0 && (
                  <div className="flex flex-col gap-3">
                    <h4 className="font-medium flex items-center gap-2">
                      <Shield className="size-4 text-primary" />
                      Detection Indicators
                    </h4>
                    <div className="grid gap-3 md:grid-cols-2">
                      {result.indicators.map((indicator, index) => (
                        <div 
                          key={index}
                          className="flex items-start gap-3 p-4 rounded-lg bg-secondary/50 border border-border/50"
                        >
                          {indicator.score > 0 ? (
                            <AlertTriangle className="size-5 text-[oklch(0.8_0.15_85)] shrink-0 mt-0.5" />
                          ) : (
                            <CheckCircle className="size-5 text-[oklch(0.75_0.18_145)] shrink-0 mt-0.5" />
                          )}
                          <div className="flex-1 min-w-0">
                            <div className="flex items-center justify-between gap-2">
                              <span className="font-medium text-sm">{indicator.name}</span>
                              <span className={`text-xs px-2 py-0.5 rounded-full ${
                                indicator.score > 0 
                                  ? "bg-[oklch(0.8_0.15_85/0.2)] text-[oklch(0.8_0.15_85)]" 
                                  : "bg-[oklch(0.75_0.18_145/0.2)] text-[oklch(0.75_0.18_145)]"
                              }`}>
                                {indicator.score > 0 ? `+${indicator.score}` : indicator.score}
                              </span>
                            </div>
                            <p className="text-xs text-muted-foreground mt-1">
                              {indicator.description}
                            </p>
                          </div>
                        </div>
                      ))}
                    </div>
                  </div>
                )}
              </div>
            ) : null}
          </CardContent>
        </Card>
      )}
    </div>
  )
}

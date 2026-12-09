#include "PluginProcessor.h"
#include <algorithm>
#include <cmath>

namespace
{
constexpr float kPi = 3.14159265358979323846f;
}

PulseDuckAudioProcessor::PulseDuckAudioProcessor()
    : AudioProcessor (BusesProperties()
                          .withInput  ("Input",     juce::AudioChannelSet::stereo(), true)
                          .withOutput ("Output",    juce::AudioChannelSet::stereo(), true)
                          .withInput  ("Sidechain", juce::AudioChannelSet::stereo(), true)),
      apvts (*this, nullptr, "PARAMETERS", createParameterLayout())
{
}

juce::AudioProcessorValueTreeState::ParameterLayout PulseDuckAudioProcessor::createParameterLayout()
{
    std::vector<std::unique_ptr<juce::RangedAudioParameter>> params;

    params.push_back (std::make_unique<juce::AudioParameterFloat> (
        juce::ParameterID { "mix", 1 }, "Mix", 0.0f, 100.0f, 100.0f));
    params.push_back (std::make_unique<juce::AudioParameterChoice> (
        juce::ParameterID { "division", 1 }, "Division",
        juce::StringArray { "1/1", "1/2", "1/4", "1/8", "1/16" }, 2));
    params.push_back (std::make_unique<juce::AudioParameterChoice> (
        juce::ParameterID { "trigger", 1 }, "Trigger",
        juce::StringArray { "Sync", "Sidechain", "Audio" }, 0));
    params.push_back (std::make_unique<juce::AudioParameterChoice> (
{ "shape", 1 }, "Shape",.push_back (std::make_unique<juce::AudioParameterFloat> (
        juce::ParameterID { "length", 1 }, "Length", 10.0f, 100.0f, 75.0f));
    params.push_back (std::make_unique<juce::AudioParameterFloat> (
        juce::ParameterID { "slope", 1 }, "Slope", -100.0f, 100.0f, 0.0f));
    params.push_back (std::make_unique<juce::AudioParameterFloat> (
        juce::ParameterID { "attack", 1 }, "Attack", 0.5f, 30.0f, 2.0f));
    params.push_back (std::make_unique<juce::AudioParameterFloat> (
        juce::ParameterID { "phase", 1 }, "Offset", -50.0f, 50.0f, 0.0f));
    params.push_back (std::make_unique<juce::AudioParameterFloat> (
        juce::ParameterID { "threshold", 1 }, "Threshold", -48.0f, 0.0f, -18.0f));
    params.push_back (std::make_unique<juce::AudioParameterBool> (
        juce::ParameterID { "bandMode", 1 }, "Band Mode", false));
    params.push_back (std::make_unique<juce::AudioParameterFloat> (
        juce::ParameterID { "crossover", 1 }, "Crossover Hz",
        juce::NormalisableRange<float> (40.0f, 4000.0f, 1.0f, 0.35f), 200.0f));
    params.push_back (std::make_unique<juce::AudioParameterFloat> (
        juce::ParameterID { "outGain", 1 }, "Output dB", -24.0f, 12.0f, 0.0f));

    return { params.begin(), params.end() };
}

void PulseDuckAudioProcessor::prepareToPlay (double sampleRate, int samplesPerBlock)
{
    currentSampleRate = sampleRate > 0.0 ? sampleRate : 44100.0;
    trigDecayCoeff = std::exp (-1.0f / (0.03f * static_cast<float> (currentSampleRate)));

    juce::dsp::ProcessSpec spec;
    spec.sampleRate = currentSampleRate;
    spec.maximumBlockSize = static_cast<juce::uint32> (std::max (1, samplesPerBlock));
    spec.numChannels = 2;
    xover.prepare (spec);
    xover.reset();

    auto resetSmoother = [this] (juce::SmoothedValue<float>& s, float val)
    {
        s.reset (currentSampleRate, 0.005);
        s.setCurrentAndTargetValue (val);
    };

    resetSmoother (mixSmoother,     apvts.getRawParameterValue ("mix")->load());
    resetSmoother (lengthSmoother,  apvts.getRawParameterValue ("length")->load());
    resetSmoother (slopeSmoother,   apvts.getRawParameterValue ("slope")->load());
    resetSmoother (attackSmoother,  apvts.getRawParameterValue ("attack")->load());
    resetSmoother (phaseSmoother,   apvts.getRawParameterValue ("phase")->load());
    resetSmoother (outGainSmoother, apvts.getRawParameterValue ("outGain")->load());

    trigEnv = 0.0f;
    trigGateOpen = false;
    oneShotActive = false;
    oneShotPhase = 0.0f;
    holdSamples = 0;
}

void PulseDuckAudioProcessor::releaseResources()
{
    xover.reset();
}

bool PulseDuckAudioProcessor::isBusesLayoutSupported (const BusesLayout& layouts) const
{
    if (layouts.getMainOutputChannelSet() != juce::AudioChannelSet::mono()
        && layouts.getMainOutputChannelSet() != juce::AudioChannelSet::stereo())
        return false;

    if (layouts.getMainOutputChannelSet() != layouts.getMainInputChannelSet())
        return false;

    const auto& sc = layouts.getChannelSet (true, 1);
    if (! sc.isDisabled()
        && sc != juce::Audio&& sc != juce::AudioChannelSet::stereo())
        return false;

    return true;
}

float PulseDuckAudioProcessor::getBeatsPerCycle (int divIdx)
{
    switch (divIdx)
    {
        case 0:  return 4.0f;
        case 1:  return 2.0f;
        case 2:  return 1.0f;
        case 3:  return 0.5f;
        default: return 0.25f;
    }
}

float PulseDuckAudioProcessor::evalCurve (float t, int shape, float lengthNorm, float slope, float attackFrac)
{
    const float atk = std::clamp (attackFrac, 0.001f, 0.25f);
    const float fade = t < atk ? 0.5f * (1.0f + std::cos ((kPi * t) / atk)) : 0.0f;

    const float len = std::clamp (lengthNorm, 0.1f, 1.0f);
    if (t >= len)
        return 1.0f;

    const float span = std::max (len - atk, 0.01f);
    const float u = std::clamp ((t - atk) / span, 0.0f, 1.0f);
    const float expPow = std::pow (2.0f, -slope * 0.015f);

    float g = 1.0f;
    switch (shape)
    {
        case 0: // Classic
            g = std::pow (std::sin (u * kPi * 0.5f), 1.6f * expPow);
            break;
        case 1: // Tight
        {
            const float u2 = std::clamp ((u - 0.15f) / 0.85f, 0.0f, 1.0f);
            g = std::pow (u2, 0.7f * expPow);
            break;
        }
        case 2: // Punch
        {
            const float u2 = std::clamp ((u - 0.25f) / 0.75f, 0.0f, 1.0f);
            g = 0.5f - 0.5f * std::cos (kPi * std::pow (u2, expPow));
            break;
        }
        case 3: // Sub
        {
            const float u2 = std::clamp ((u - 0.40f) / 0.60f, 0.0f, 1.0f);
            g = std::pow (u2, 0.55f * expPow);
            break;
        }
        case 4: // Steep
            g = std::pow (u, 0.45f * expPow);
            break;
        Double float ud = d - std::floor (d);
            g = std::pow (std::sin (ud * kPi * 0.5f), 1.3f * expPow);
            break;
        }
    }

    return std::clamp (std::max (g, fade), 0.0f, 1.0f);
}

void PulseDuckAudioProcessor::processBlock (juce::AudioBuffer<float>& buffer, juce::MidiBuffer&)
{
    juce::ScopedNoDenormals noDenormals;

    auto mainBus = getBusBuffer (buffer, true, 0);
    const int numChannels = mainBus.getNumChannels();
    const int numSamples  = mainBus.getNumSamples();
    if (numChannels == 0 || numSamples == 0)
        return;

    const bool hasSC = getBusCount (true) > 1 && getBusBuffer (buffer, true, 1).getNumChannels() > 0;
    auto scBus = hasSC ? getBusBuffer (buffer, true, 1) : mainBus;
    const int scChannels = hasSC ? scBus.getNumChannels() : 0;

    const int divIdx   = static_cast<int> (apvts.getRawParameterValue ("division")->load());
    const int trigMode = static_cast<int> (apvts.getRawParameterValue ("trigger")->load());
    const int shapeIdx = static_cast<int> (apvts.getRawParameterValue ("shape")->load());
    const bool bandOn  = apvts.getRawParameterValue ("bandMode")->load() >= 0.5f;
    const float xoverHz = std::clamp (apvts.getRawParameterValue ("crossover")->load(), 40.0f, 4000.0f);
    const float threshLin = juce::Decibels::decibelsToGain (apvts.getRawParameterValue ("threshold")->load());

    xover.setCutoffFrequency (xoverHz);

    mixSmoother.setTargetValue     (apvts.getRawParameterValue ("mix")->load());
    lengthSmoother.setTargetValue  (apvts.getRawParameterValue ("length")->load());
    slopeSmoother.setTargetValue   (apvts.getRawParameterValue ("slope")->load());
    attackSmoother.setTargetValue  (apvts.getRawParameterValue ("attack")->load());
    phaseSmoother.setTargetValue   (apvts.getRawParameterValue ("phase")->load());
    outGainSmoother.setTargetValue (apvts.getRawParameterValue ("outGain")->load());

    double bpm = 120.0;
    double ppqStart = 0.0;
    bool playing = false;

    if (auto* ph = getPlayHead())
    {
        if (auto pos = ph->getPosition())
        {
            if (auto b = pos->getBpm())
                if (*b > 0.0) bpm = *b;
            if (auto p = pos->getPpqPosition())
                ppqStart = *p;
            playing = pos->getIsPlaying();
        }
    }

    const float sr = static_cast<float> (currentSampleRate);
    const float beatsPerCycle = getBeatsPerCycle (divIdx);
    const double beatsPerSample = bpm / (60.0 * currentSampleRate);
    const float samplesPerBeat = static_cast<float> ((60.0 / bpm) * currentSampleRate);
    const float cycleSamples = std::max (samplesPerBeat * beatsPerCycle, 64.0f);
    const float oneShotStep = 1.0f / cycleSamples;
    const int minHoldSamples = static_cast<int> (sr * 0.045f);

    for (int i = 0; i < numSamples; ++i)
    {
        const float mix        = std::clamp (mixSmoother.getNextValue() * 0.01f, 0.0f, 1.0f);
        const float lengthNorm = std::clamp (lengthSmoother.getNextValue() * 0.01f, 0.1f, 1.0f);
        const float slope      = std::clamp (slopeSmoother.getNextValue(), -100.0f, 100.0f);
        const float attackMs   = std::clamp (attackSmoother.getNextValue(), 0.5f, 30.0f);
        const float phasePct   = std::clamp (phaseSmoother.getNextValue(), -50.0f, 50.0f);
        const float outGain    = juce::Decibels::decibelsToGain (outGainSmoother.getNextValue());
        const float attackFrac = (attackMs * 0.001f * sr) / cycleSamples;

        float cyclePhase = 0.0f;
        bool duckActive = false;

        if (trigMode == 0)
        {
            if (playing)
            {
                duckActive = true;
                const double beatNow = ppqStart + static_cast<double> (i) * beatsPerSample;
                double rawPhase = (beatNow / static_cast<double> (beatsPerCycle)) + static_cast<double> (phasePct * 0.01f);
                rawPhase = rawPhase - std::floor (rawPhase);
                cyclePhase = static_cast<float> (rawPhase);
            }
        }
        else
        {
            float detSample = 0.0f;
            if (trigMode == 1)
            {
                if (scChannels > 0)
                {
                    for (int c = 0; c < scChannels; ++c)
                        detSample += std::abs (scBus.getSample (c, i));
                    detSample /= static_cast<float> (scChannels);
                }
            }
            else
            {
                for (int c = 0; c < numChannels; ++c)
                    detSample += std::abs (mainBus.getSample (c, i));
                detSample /= static_cast<float> (numChannels);
            }

            if (detSample > trigEnv)
                trigEnv = detSample;
            else
                trigEnv *= trigDecayCoeff;

            if (holdSamples > 0)
                --holdSamples;

            if (trigEnv > threshLin && ! trigGateOpen && holdSamples <= 0)
            {
                trigGateOpen = true;
                oneShotActive = true;
                oneShotPhase = 0.0f;
                holdSamples = minHoldSamples;
            }
            else if (trigEnv < threshLin * 0.5f)
            {
                trigGateOpen = false;
            }

            if (oneShotActive)
            {
                duckActive = true;
                cyclePhase = std::clamp (oneShotPhase + phasePct * 0.005f, 0.0f, 0.9999f);
                oneShotPhase += oneShotStep;
                if (oneShotPhase >= 1.0f)
                {
                    oneShotPhase = 0.0f;
                    oneShotActive = false;
                }
            }
        }

        const float curveGain = duckActive ? evalCurve (cyclePhase, shapeIdx, lengthNorm, slope, attackFrac) : 1.0f;
        const float duckGain  = 1.0f + mix * (curveGain - 1.0f);

        for (int ch = 0; ch < numChannels; ++ch)
        {
            const float dry = mainBus.getSample (ch, i);
            float wet = dry;

            if (bandOn && ch < 2)
            {
                float low = 0.0f, high = 0.0f;
                xover.processSample (ch, dry, low, high);
                wet = low * duckGain + high;
            }
            else
            {
                wet = dry * duckGain;
            }

            mainBus.setSample (ch, i, std::clamp (wet * outGain, -1.0f, 1.0f));
        }
    }
}

juce::AudioProcessorEditor* PulseDuckAudioProcessor::createEditor()
{
    return new juce::GenericAudioProcessorEditor (*this);
}

void PulseDuckAudioProcessor::getStateInformation (juce::MemoryBlock& destData)
{
    auto state = apvts.copyState();
    std::unique_ptr<juce::XmlElement> xml (state.createXml());
    copyXmlToBinary (*xml, destData);
}

void PulseDuckAudioProcessor::setStateInformation (const void* data, int sizeInBytes)
{
    std::unique_ptr<juce::XmlElement> xmlState (getXmlFromBinary (data, sizeInBytes));
    if (xmlState != nullptr && xmlState->hasTagName (apvts.state.getType()))
        apvts.replaceState (juce::ValueTree::fromXml (*xmlState));
}

juce::AudioProcessor* JUCE_CALLTYPE createPluginFilter()
{
    return new PulseDuckAudioProcessor();
}

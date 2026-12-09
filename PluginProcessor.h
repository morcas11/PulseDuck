#pragma once

#include <juce_audio_processors/juce_audio_processors.h>
#include <juce_dsp/juce_dsp.h>

class PulseDuckAudioProcessor : public juce::AudioProcessor
{
public:
    PulseDuckAudioProcessor();
    ~PulseDuckAudioProcessor() override = default;

    void prepareToPlay (double sampleRate, int samplesPerBlock) override;
    void releaseResources() override;
    bool isBusesLayoutSupported (const BusesLayout& layouts) const override;
    void processBlock (juce::AudioBuffer<float>&, juce::MidiBuffer&) override;

    juce::AudioProcessorEditor* createEditor() override;
    bool hasEditor() const override { return true; }

    const juce::String getName() const override { return "Pulse Duck"; }
    bool acceptsMidi() const override { return false; }
    bool producesMidi() const override { return false; }
    bool isMidiEffect() const override { return false; }
    double getTailLengthSeconds() const override { return 0.0; }

    int getNumPrograms() override { return 1; }
    int getCurrentProgram() override { return 0; }
    void setCurrentProgram (int) override {}
    const juce::String getProgramName (int) override { return {}; }
    void changeProgramName (int, const juce::String&) override {}

    void getStateInformation (juce::MemoryBlock& destData) override;
    void setStateInformation (const void* data, int sizeInBytes) override;

    static juce::AudioProcessorValueTreeState::ParameterLayout createParameterLayout();
    juce::AudioProcessorValueTreeState apvts;

private:
    static float getBeatsPerCycle (int divIdx);
    static float evalCurve (float t, int shape, float lengthNorm, float slope, float attackFrac);

    double currentSampleRate = 44100.0;

    juce::dsp::LinkwitzRileyFilter<float> xover;

    float trigEnv = 0.0f;
    float trigDecayCoeff = 0.999f;
    bool trigGateOpen = false;
    bool oneShotActive = false;
    float oneShotPhase = 0.0f;
    int holdSamples = 0;

    juce::SmoothedValue<float> mixSmoother;
    juce::SmoothedValue<float> lengthSmoother;
    juce::SmoothedValue<float> slopeSmoother;
    juce::SmoothedValue<float> attackSmoother;
    juce::SmoothedValue<float> phaseSmoother;
    juce::SmoothedValue<float> outGainSmoother;

    JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR (PulseDuckAudioProcessor)
};

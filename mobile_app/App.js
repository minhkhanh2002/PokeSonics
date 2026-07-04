import React, { useState, useEffect, useRef } from 'react';
import { StyleSheet, Text, View, TouchableOpacity, Image, Animated, Easing, Dimensions, Platform } from 'react-native';
import { useAudioRecorder, RecordingPresets } from 'expo-audio';
import * as FileSystem from 'expo-file-system/legacy';
import { PokemonImages } from './images';


const { width } = Dimensions.get('window');

// Constants must match Python training script
const SR = 8000;
const DURATION = 10.0;
const SAMPLES = SR * DURATION;

export default function App() {
  const [isReady, setIsReady] = useState(false);
  const [isRecording, setIsRecording] = useState(false);
  const [prediction, setPrediction] = useState(null);
  const [model, setModel] = useState(null);
  const [statusText, setStatusText] = useState('Đang tải mô hình AI...');
  
  const audioRecorder = useAudioRecorder(RecordingPresets.HIGH_QUALITY);

  // Animations
  const pulseAnim = useRef(new Animated.Value(1)).current;

  useEffect(() => {
    async function init() {
      try {
        setIsReady(true);
        setStatusText('Sẵn sàng bắt Pokemon!');
      } catch (e) {
        console.warn(e);
        setStatusText('Lỗi khởi tạo: ' + e.message);
      }
    }
    init();
  }, []);

  const startPulse = () => {
    Animated.loop(
      Animated.sequence([
        Animated.timing(pulseAnim, {
          toValue: 1.5,
          duration: 1000,
          easing: Easing.inOut(Easing.ease),
          useNativeDriver: true,
        }),
        Animated.timing(pulseAnim, {
          toValue: 1,
          duration: 1000,
          easing: Easing.inOut(Easing.ease),
          useNativeDriver: true,
        })
      ])
    ).start();
  };

  const stopPulse = () => {
    pulseAnim.stopAnimation();
    pulseAnim.setValue(1);
  };

  const startRecording = async () => {
    try {
      if (!isReady) return;
      
      setPrediction(null);
      setIsRecording(true);
      setStatusText('Đang lắng nghe (2s)...');
      startPulse();

      await audioRecorder.prepareToRecordAsync();
      await audioRecorder.record();

      // Auto stop after 2 seconds
      setTimeout(() => {
        stopRecording();
      }, 2000);

    } catch (err) {
      console.error('Failed to start recording', err);
      setIsRecording(false);
      stopPulse();
    }
  };

  const stopRecording = async () => {
    try {
      setIsRecording(false);
      stopPulse();
      setStatusText('Đang phân tích âm thanh...');
      
      await audioRecorder.stop();
      const uri = audioRecorder.uri;
      
      await processAudio(uri);
    } catch (err) {
      console.error('Failed to stop recording', err);
      setStatusText('Lỗi thu âm!');
    }
  };

  const processAudio = async (uri) => {
    try {
      const formData = new FormData();

      if (Platform.OS === 'web') {
        const response = await fetch(uri);
        const arrayBuffer = await response.arrayBuffer();
        
        // Decode browser audio format (webm/ogg) into raw PCM
        const audioCtx = new (window.AudioContext || window.webkitAudioContext)({ sampleRate: 16000 });
        const audioBuffer = await audioCtx.decodeAudioData(arrayBuffer);
        const float32Data = audioBuffer.getChannelData(0);
        
        // Convert to blob and append
        const fileBlob = new Blob([float32Data.buffer], { type: 'application/octet-stream' });
        formData.append('audio', fileBlob, 'recording.raw');
        formData.append('format', 'raw_float32');
      } else {
        // Native fallback if needed, but since we test on Web we'll just try fetch anyway
        const response = await fetch(uri);
        const fileBlob = await response.blob();
        formData.append('audio', fileBlob, 'recording.wav');
      }

      const apiResponse = await fetch('https://sarah-height-comply-intelligence.trycloudflare.com/analyze', {
          method: 'POST',
          body: formData,
      });
      
      const result = await apiResponse.json();
      
      if (apiResponse.ok && result.pokemon_id) {
          setPrediction({
            label: result.pokemon_id,
            confidence: (result.confidence * 100).toFixed(1)
          });
          setStatusText(`Đã tìm thấy! (${(result.confidence * 100).toFixed(1)}% chính xác)`);
      } else {
          setStatusText('Không nhận ra âm thanh: ' + (result.error || 'Unknown error'));
      }
    } catch (err) {
      console.error('Inference error', err);
      setStatusText('Lỗi phân tích: ' + err.message);
    }
  };

  return (
    <View style={styles.container}>
      <View style={styles.header}>
        <Text style={styles.title}>PokeMeza</Text>
        <Text style={styles.subtitle}>Âm thanh máy game</Text>
      </View>

      <View style={styles.radarContainer}>
        <Animated.View style={[
          styles.radarRing,
          { transform: [{ scale: pulseAnim }], opacity: isRecording ? 0.6 : 0 }
        ]} />
        <TouchableOpacity 
          style={[styles.listenButton, isRecording && styles.listenButtonActive]}
          onPress={isRecording ? () => stopRecording() : startRecording}
          disabled={!isReady}
        >
          <Text style={styles.listenButtonText}>
            {isRecording ? 'Dừng' : 'Lắng Nghe'}
          </Text>
        </TouchableOpacity>
      </View>

      <Text style={styles.statusText}>{statusText}</Text>

      {prediction && (
        <View style={styles.resultContainer}>
          <Image 
            source={PokemonImages[prediction.label] || PokemonImages['pikachu_3']} 
            style={styles.pokemonImage}
            resizeMode="contain"
          />
          <Text style={styles.pokemonName}>{prediction.label.split('_')[0].toUpperCase()}</Text>
        </View>
      )}
    </View>
  );
}

const styles = StyleSheet.create({
  container: {
    flex: 1,
    backgroundColor: '#0f172a', // Dark modern background
    alignItems: 'center',
    justifyContent: 'center',
  },
  header: {
    position: 'absolute',
    top: 60,
    alignItems: 'center',
  },
  title: {
    fontSize: 40,
    fontWeight: '900',
    color: '#38bdf8',
    letterSpacing: 2,
    textShadowColor: 'rgba(56, 189, 248, 0.5)',
    textShadowOffset: { width: 0, height: 0 },
    textShadowRadius: 10,
  },
  subtitle: {
    fontSize: 16,
    color: '#94a3b8',
    marginTop: 5,
  },
  radarContainer: {
    alignItems: 'center',
    justifyContent: 'center',
    marginVertical: 40,
  },
  radarRing: {
    position: 'absolute',
    width: 150,
    height: 150,
    borderRadius: 75,
    backgroundColor: '#0ea5e9',
  },
  listenButton: {
    width: 140,
    height: 140,
    borderRadius: 70,
    backgroundColor: '#1e293b',
    alignItems: 'center',
    justifyContent: 'center',
    borderWidth: 4,
    borderColor: '#0ea5e9',
    shadowColor: '#0ea5e9',
    shadowOffset: { width: 0, height: 0 },
    shadowOpacity: 0.8,
    shadowRadius: 15,
    elevation: 10,
    zIndex: 10,
  },
  listenButtonActive: {
    borderColor: '#ef4444',
    shadowColor: '#ef4444',
  },
  listenButtonText: {
    color: '#f8fafc',
    fontSize: 20,
    fontWeight: 'bold',
  },
  statusText: {
    color: '#cbd5e1',
    fontSize: 18,
    marginTop: 20,
    fontWeight: '500',
  },
  resultContainer: {
    marginTop: 40,
    alignItems: 'center',
    backgroundColor: 'rgba(30, 41, 59, 0.7)',
    padding: 30,
    borderRadius: 24,
    borderWidth: 1,
    borderColor: '#334155',
    width: width * 0.8,
  },
  pokemonImage: {
    width: 180,
    height: 180,
  },
  pokemonName: {
    marginTop: 20,
    fontSize: 28,
    fontWeight: 'bold',
    color: '#fff',
    letterSpacing: 1,
  }
});

#pragma once
#include <cstdint>
#include <ostream>
#include <stdexcept>

namespace IQM::DeepJSD {
// Values are collected only within an evaluation (or the separate model-init
// scope). Batch events are published only after submission, fence completion,
// and any associated host copy have succeeded.
#define IQM_DEEPJSD_COUNTER_FIELDS(X) \
 X(cpuMetricFallbackCalls,"cpu_metric_fallback_calls") \
 X(cpuNormalizationCalls,"cpu_normalization_calls") \
 X(cpuDownsamplingCalls,"cpu_downsampling_calls") \
 X(intermediateTensorHostReadbackCount,"intermediate_tensor_host_readback_count") \
 X(intermediateTensorHostReadbackBytes,"intermediate_tensor_host_readback_bytes") \
 X(intermediateTensorHostReuploadCount,"intermediate_tensor_host_reupload_count") \
 X(intermediateTensorHostReuploadBytes,"intermediate_tensor_host_reupload_bytes") \
 X(layerMeanHostReadbackCount,"layer_mean_host_readback_count") \
 X(finalScoreReadbackBytes,"final_score_readback_bytes") \
 X(gpuPreprocessingDispatches,"gpu_preprocessing_dispatches") \
 X(gpuFeatureDispatches,"gpu_feature_dispatches") \
 X(gpuMetricDispatches,"gpu_metric_dispatches") \
 X(gpuAggregationDispatches,"gpu_aggregation_dispatches") \
 X(totalGpuDispatches,"total_gpu_dispatches") \
 X(inputRgbUploadCount,"input_rgb_upload_count") \
 X(inputRgbUploadBytes,"input_rgb_upload_bytes") \
 X(modelUploadCount,"model_upload_count") \
 X(modelUploadBytes,"model_upload_bytes") \
 X(fixedParameterUploadCount,"fixed_parameter_upload_count") \
 X(fixedParameterUploadBytes,"fixed_parameter_upload_bytes") \
 X(stagingToDeviceCopyCount,"staging_to_device_copy_count") \
 X(stagingToDeviceCopyBytes,"staging_to_device_copy_bytes") \
 X(gpuToGpuCopyCount,"gpu_to_gpu_copy_count") \
 X(gpuToGpuCopyBytes,"gpu_to_gpu_copy_bytes") \
 X(deviceReadbackCopyCount,"device_readback_copy_count") \
 X(deviceReadbackCopyBytes,"device_readback_copy_bytes") \
 X(deviceFillCount,"device_fill_count") \
 X(deviceFillBytes,"device_fill_bytes") \
 X(successfulGpuSubmissions,"successful_gpu_submissions")
struct GpuExecutionCounters {
#define IQM_DECLARE_COUNTER(member,key) uint64_t member=0;
 IQM_DEEPJSD_COUNTER_FIELDS(IQM_DECLARE_COUNTER)
#undef IQM_DECLARE_COUNTER
 bool diagnosticTraceEnabled=false;
 bool completed=false;
 void add(const GpuExecutionCounters& other) {
#define IQM_ADD_COUNTER(member,key) member+=other.member;
  IQM_DEEPJSD_COUNTER_FIELDS(IQM_ADD_COUNTER)
#undef IQM_ADD_COUNTER
  diagnosticTraceEnabled=diagnosticTraceEnabled || other.diagnosticTraceEnabled;
 }
};
inline thread_local GpuExecutionCounters* activeRuntimeCounters=nullptr;
class RuntimeCounterScope {
 GpuExecutionCounters* previous_;
public:
 explicit RuntimeCounterScope(GpuExecutionCounters& counters):previous_(activeRuntimeCounters) {activeRuntimeCounters=&counters;}
 ~RuntimeCounterScope() {activeRuntimeCounters=previous_;}
 RuntimeCounterScope(const RuntimeCounterScope&)=delete;
 RuntimeCounterScope& operator=(const RuntimeCounterScope&)=delete;
};
enum class DispatchCategory {Preprocessing,Feature,Metric,Aggregation};
enum class UploadCategory {InputRgb,Model,FixedParameter,Intermediate};
enum class ReadbackCategory {Intermediate,LayerMean,FinalScore};
struct RuntimeBatch {
 GpuExecutionCounters events;
 bool committed=false;
 void dispatch(DispatchCategory category) {
  ++events.totalGpuDispatches;
  switch(category) {
   case DispatchCategory::Preprocessing:++events.gpuPreprocessingDispatches;break;
   case DispatchCategory::Feature:++events.gpuFeatureDispatches;break;
   case DispatchCategory::Metric:++events.gpuMetricDispatches;break;
   case DispatchCategory::Aggregation:++events.gpuAggregationDispatches;break;
  }
 }
 void upload(uint64_t bytes,UploadCategory category) {
  switch(category) {
   case UploadCategory::InputRgb:++events.inputRgbUploadCount;events.inputRgbUploadBytes+=bytes;break;
   case UploadCategory::Model:++events.modelUploadCount;events.modelUploadBytes+=bytes;break;
   case UploadCategory::FixedParameter:++events.fixedParameterUploadCount;events.fixedParameterUploadBytes+=bytes;break;
   case UploadCategory::Intermediate:++events.intermediateTensorHostReuploadCount;events.intermediateTensorHostReuploadBytes+=bytes;break;
  }
 }
 void stagingCopy(uint64_t bytes) {++events.stagingToDeviceCopyCount;events.stagingToDeviceCopyBytes+=bytes;}
 void gpuCopy(uint64_t bytes) {++events.gpuToGpuCopyCount;events.gpuToGpuCopyBytes+=bytes;}
 void fill(uint64_t bytes) {++events.deviceFillCount;events.deviceFillBytes+=bytes;}
 void deviceReadbackCopy(uint64_t bytes) {++events.deviceReadbackCopyCount;events.deviceReadbackCopyBytes+=bytes;}
 void hostReadback(uint64_t bytes,ReadbackCategory category) {
  if(category==ReadbackCategory::FinalScore) events.finalScoreReadbackBytes+=bytes;
  else {
   ++events.intermediateTensorHostReadbackCount;events.intermediateTensorHostReadbackBytes+=bytes;
   if(category==ReadbackCategory::LayerMean)++events.layerMeanHostReadbackCount;
  }
 }
 void completeAfterFence() {
  if(committed)throw std::logic_error("Runtime batch published twice");
  committed=true;++events.successfulGpuSubmissions;
  if(activeRuntimeCounters)activeRuntimeCounters->add(events);
 }
};
inline void recordCpuNormalization() {if(activeRuntimeCounters)++activeRuntimeCounters->cpuNormalizationCalls;}
inline void recordCpuDownsampling() {if(activeRuntimeCounters)++activeRuntimeCounters->cpuDownsamplingCalls;}
inline void writeRuntimeCountersJson(std::ostream& out,const GpuExecutionCounters& counters) {
 out<<"{\"completed\":"<<(counters.completed?"true":"false")
    <<",\"diagnostic_trace_enabled\":"<<(counters.diagnosticTraceEnabled?"true":"false");
#define IQM_WRITE_COUNTER(member,key) out<<",\"" key "\":"<<counters.member;
 IQM_DEEPJSD_COUNTER_FIELDS(IQM_WRITE_COUNTER)
#undef IQM_WRITE_COUNTER
 out<<",\"cpu_metric_fallback_provenance\":\"absent_production_path_source_audit\""
    <<",\"vulkan_validation_errors\":null,\"vulkan_validation_warnings\":null"
    <<",\"validation_provenance\":\"external_process_validation_log_collector\"}";
}
#undef IQM_DEEPJSD_COUNTER_FIELDS
}
